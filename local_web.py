"""
local_web.py

This module plays TWO roles:

1) HTTP Server (user-facing):
   - Serves HTML UI
   - Accepts browser requests (/api/submit, /api/job/<job_id>)
   - Manages long-running jobs using polling (NOT blocking HTTP)

2) TCP RPC Client (system-facing):
   - Communicates with rpc_server.py via raw TCP sockets
   - Uses a custom length-prefixed protocol
   - Delegates heavy LLM inference to the server (rpc_server.py)

Design goals:
- Practice low-level socket programming (TCP framing, recvall, timeout)
- Decouple HTTP lifecycle from long-running computation
- Support Cloudflare Tunnel without exposing internal TCP ports
"""
from __future__ import annotations

import json
import socket
import struct
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal


# ========= Types / Constants =========

Mode = Literal["general", "love", "career", "money"]
ALLOWED_MODES: set[str] = {"general", "love", "career", "money"}


# ========= Paths / Static files =========

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = BASE_DIR / "templates" / "index.html"
CARD_SCAN_DIR = BASE_DIR / "card_scan"


def load_index_html() -> str:
	"""
	Load index.html from disk. Load on each request.
	"""
	return INDEX_HTML_PATH.read_text(encoding="utf-8")


# ========= RPC config =========
# INTERNAL ONLY: Browser never connects to this.
# Browser  --> HTTP (local_web.py)
# local_web.py --> TCP RPC --> rpc_server.py
#
# Cloudflare Tunnel terminates at HTTP layer only.
# The raw TCP socket remains local for safety and simplicity.

RPC_HOST = "127.0.0.1"
RPC_PORT = 5555

# ========= In-memory state (jobs + queue) =========

# JOBS acts as an in-memory job table.
# - HTTP requests should return quickly.
# - LLM inference may take time (minutes).
# - Browser polls job status asynchronously.

JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()

# FIFO queue (single worker -> deterministic ordering)
QUEUE: deque[str] = deque()
QUEUE_LOCK = threading.Lock()

CURRENT_JOB_ID: str | None = None

_WORKER_STARTED = False
_WORKER_STARTED_LOCK = threading.Lock()


# ========= ETA stats =========

ETA_HISTORY_MAX = 30
ETA_DURATIONS: deque[float] = deque(maxlen=ETA_HISTORY_MAX)  # seconds per finished job
ETA_LOCK = threading.Lock()


# ========= HTTP helpers =========

def send_json(h: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
	data = json.dumps(payload, ensure_ascii=False).encode("utf-8")  # 把 Python dict 轉成 JSON 字串
	h.send_response(status)
	h.send_header("Content-Type", "application/json; charset=utf-8")
	h.send_header("Content-Length", str(len(data)))
	h.end_headers()
	h.wfile.write(data)


def send_html(h: BaseHTTPRequestHandler, html: str) -> None:
	body = html.encode("utf-8")
	h.send_response(200)
	h.send_header("Content-Type", "text/html; charset=utf-8")
	h.send_header("Content-Length", str(len(body)))
	h.end_headers()
	h.wfile.write(body)


def send_jpg_file(h: BaseHTTPRequestHandler, file_path: Path) -> None:
	data = file_path.read_bytes()
	h.send_response(200)
	h.send_header("Content-Type", "image/jpeg")
	h.send_header("Content-Length", str(len(data)))
	h.end_headers()
	h.wfile.write(data)


# ========= RPC client (same protocol as rpc_server.py) =========

def _recvall(conn: socket.socket, n: int) -> bytes:
	buf = b""
	while len(buf) < n:
		chunk = conn.recv(n - len(buf))
		if not chunk:
			raise ConnectionError("socket closed")
		buf += chunk
	return buf


def rpc_call_tarot(
	payload: dict[str, Any],
	host: str = RPC_HOST,
	port: int = RPC_PORT,
	timeout: float = 600.0,
) -> dict[str, Any]:
	data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
	header = struct.pack("!I", len(data))

	with socket.create_connection((host, port), timeout=timeout) as conn:
		conn.sendall(header + data)

		raw_len = _recvall(conn, 4)
		(msg_len,) = struct.unpack("!I", raw_len)

		raw = _recvall(conn, msg_len)
		return json.loads(raw.decode("utf-8"))


# ========= Job / Queue logic =========

def _validate_submit(payload: dict[str, Any]) -> tuple[bool, str]:
	mode = str(payload.get("mode", "")).strip()
	question = str(payload.get("question", "")).strip()
	information = str(payload.get("information", "")).strip()

	if mode not in ALLOWED_MODES:
		return False, "mode must be one of: general/love/career/money"
	if len(question) < 3:
		return False, "question too short"
	if len(question) > 5000 or len(information) > 5000:
		return False, "text too long"
	return True, ""


def _cleanup_jobs(now: float, ttl_seconds: float = 3600.0) -> None:
	"""
	Best-effort cleanup to avoid unbounded memory usage.
	Also removes expired jobs from the waiting queue.
	"""
	to_delete: list[str] = []
	for jid, j in JOBS.items():
		created_at = float(j.get("created_at", now))
		if now - created_at > ttl_seconds:
			to_delete.append(jid)

	if to_delete:
		to_delete_set = set(to_delete)
		with QUEUE_LOCK:
			keep = deque([x for x in QUEUE if x not in to_delete_set])
			QUEUE.clear()
			QUEUE.extend(keep)

	for jid in to_delete:
		JOBS.pop(jid, None)


def ensure_worker_started() -> None:
	global _WORKER_STARTED
	with _WORKER_STARTED_LOCK:
		if _WORKER_STARTED:
			return
		_WORKER_STARTED = True
	threading.Thread(target=queue_worker_loop, daemon=True).start()


def queue_worker_loop() -> None:
	"""
	Single worker:
	- pops from QUEUE
	- sets job status to running
	- calls rpc_server
	- stores result and duration stats (ETA)
	"""
	global CURRENT_JOB_ID

	while True:
		job_id: str | None = None
		with QUEUE_LOCK:
			if QUEUE:
				job_id = QUEUE.popleft()

		if job_id is None:
			time.sleep(0.05)
			continue

		with JOBS_LOCK:
			job = JOBS.get(job_id)
			if not job:
				continue
			payload = job["payload"]
			job["status"] = "running"
			job["started_at"] = time.time()

		with QUEUE_LOCK:
			CURRENT_JOB_ID = job_id

		try:
			result = rpc_call_tarot(payload)
		except Exception as e:
			result = {"ok": False, "error": f"rpc failed: {type(e).__name__}: {e}"}

		with JOBS_LOCK:
			job2 = JOBS.get(job_id)
			if job2:
				job2["status"] = "done"
				job2["result"] = result
				job2["finished_at"] = time.time()

				# Update ETA moving average
				try:
					started_at = float(job2.get("started_at") or 0.0)
					finished_at = float(job2.get("finished_at") or 0.0)
					dur = finished_at - started_at
					if dur > 0:
						with ETA_LOCK:
							ETA_DURATIONS.append(dur)
				except Exception:
					pass

		with QUEUE_LOCK:
			if CURRENT_JOB_ID == job_id:
				CURRENT_JOB_ID = None


def get_queue_info(job_id: str) -> tuple[int | None, int, str | None]:
	"""
	Returns:
		position: 1-based position in QUEUE, or None if not in queue
		queue_len: number of waiting jobs (QUEUE length)
		current_job_id: job currently running, or None
	"""
	with QUEUE_LOCK:
		q_list = list(QUEUE)
		cur = CURRENT_JOB_ID

	pos: int | None = None
	try:
		pos = q_list.index(job_id) + 1
	except ValueError:
		pos = None

	return pos, len(q_list), cur


def _avg_duration_seconds() -> float | None:
	with ETA_LOCK:
		if not ETA_DURATIONS:
			return None
		return sum(ETA_DURATIONS) / len(ETA_DURATIONS)


def _estimate_eta_seconds(job_id: str, status: str, position: int | None, current_job_id: str | None) -> float | None:
	"""
	ETA semantics:
	- pending: time until completion (queue wait + service time)
	- running: time until completion
	- done: 0
	If we have no history (no finished jobs), return None.
	"""
	avg = _avg_duration_seconds()
	if avg is None:
		return None

	now = time.time()

	if status == "done":
		return 0.0

	# Remaining time of currently running job (if any)
	current_remaining = 0.0
	if current_job_id:
		with JOBS_LOCK:
			cur_job = JOBS.get(current_job_id)
			cur_started = float((cur_job or {}).get("started_at") or 0.0)
		if cur_started > 0:
			elapsed = now - cur_started
			current_remaining = max(avg - elapsed, 0.0)

	if status == "running":
		with JOBS_LOCK:
			my_job = JOBS.get(job_id)
			my_started = float((my_job or {}).get("started_at") or 0.0)
		if my_started > 0:
			elapsed = now - my_started
			return max(avg - elapsed, 0.0)
		return current_remaining

	# pending
	ahead = 0 if position is None else max(position - 1, 0)
	eta = current_remaining + (ahead * avg) + avg
	return max(eta, 0.0)


def make_safe_job(job_id: str, job: dict[str, Any]) -> dict[str, Any]:
	"""
	Serialize job info for browser polling endpoint.
	Includes queue position and ETA estimate.
	"""
	pos, qlen, cur = get_queue_info(job_id)
	status = str(job.get("status") or "")

	eta = _estimate_eta_seconds(
		job_id=job_id,
		status=status,
		position=pos,
		current_job_id=cur,
	)
	avg = _avg_duration_seconds()

	return {
		"job_id": job_id,
		"status": status,
		"result": job.get("result"),
		"created_at": job.get("created_at"),
		"started_at": job.get("started_at"),
		"finished_at": job.get("finished_at"),

		"position": pos,
		"queue_len": qlen,
		"current_job_id": cur,

		"eta_seconds": eta,
		"avg_seconds": avg,  # optional debug
	}


# ========= HTTP handler =========

class Handler(BaseHTTPRequestHandler):
	def do_GET(self) -> None:
		if self.path == "/favicon.ico":
			self.send_response(204)
			self.end_headers()
			return

		if self.path == "/" or self.path.startswith("/index.html"):
			try:
				send_html(self, load_index_html())
			except FileNotFoundError:
				send_json(self, 500, {"ok": False, "error": "templates/index.html not found"})
			return

		# static images: /card_scan/12.jpg
		if self.path.startswith("/card_scan/"):
			name = self.path.split("/card_scan/", 1)[1].strip()
			if not name.endswith(".jpg"):
				send_json(self, 404, {"ok": False, "error": "not found"})
				return

			if "/" in name or "\\" in name:
				send_json(self, 400, {"ok": False, "error": "bad path"})
				return

			try:
				num = int(name[:-4])
				if not (0 <= num <= 77):
					raise ValueError("bad number")
			except Exception:
				send_json(self, 400, {"ok": False, "error": "bad image name"})
				return

			file_path = CARD_SCAN_DIR / f"{num}.jpg"
			if not file_path.exists():
				send_json(self, 404, {"ok": False, "error": "image not found"})
				return

			send_jpg_file(self, file_path)
			return

		if self.path.startswith("/api/job/"):
			job_id = self.path.split("/api/job/", 1)[1].strip()
			with JOBS_LOCK:
				job = JOBS.get(job_id)

			if not job:
				send_json(self, 404, {"ok": False, "error": "job not found"})
			else:
				send_json(self, 200, make_safe_job(job_id, job))
			return

		send_json(self, 404, {"ok": False, "error": "not found"})

	def do_POST(self) -> None:
		if self.path != "/api/submit":
			send_json(self, 404, {"ok": False, "error": "not found"})
			return

		try:
			length = int(self.headers.get("Content-Length", "0"))
			raw = self.rfile.read(length)
			payload = json.loads(raw.decode("utf-8"))
		except Exception as e:
			send_json(self, 400, {"ok": False, "error": f"invalid json: {e}"})
			return

		ok, err = _validate_submit(payload)
		if not ok:
			send_json(self, 400, {"ok": False, "error": err})
			return

		clean_payload = {
			"mode": str(payload["mode"]).strip(),
			"question": str(payload["question"]).strip(),
			"information": str(payload.get("information", "")).strip(),
		}

		job_id = uuid.uuid4().hex
		now = time.time()

		with JOBS_LOCK:
			_cleanup_jobs(now, ttl_seconds=3600.0)
			JOBS[job_id] = {
				"status": "pending",
				"payload": clean_payload,
				"result": None,
				"created_at": now,
				"started_at": None,
				"finished_at": None,
			}

		with QUEUE_LOCK:
			QUEUE.append(job_id)

		ensure_worker_started()
		send_json(self, 200, {"ok": True, "job_id": job_id})

	def log_message(self, fmt: str, *args: Any) -> None:
		print(f"[HTTP] {self.client_address[0]} - {fmt % args}")


# ========= Main =========

def get_local_ip() -> str:
	try:
		s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
		s.connect(("8.8.8.8", 80))
		ip = s.getsockname()[0]
		s.close()
		return ip
	except Exception:
		return "127.0.0.1"


def main() -> None:
	host = "127.0.0.1"
	port = 8080
	server = ThreadingHTTPServer((host, port), Handler)

	print("Web server running:")
	print(f"  本機：http://127.0.0.1:{port}/")
	print("  公網：https://tarot.kalenchen9099.uk  （Cloudflare Tunnel）")
	print(f"RPC target: {RPC_HOST}:{RPC_PORT} (local TCP)")

	ensure_worker_started()
	server.serve_forever()


if __name__ == "__main__":
	main()
