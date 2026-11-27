/**
 * EventSource client with automatic reconnection for /api/jobs/:id/events.
 */
export class JobSSEClient {
  constructor(jobId, handlers) {
    this.jobId = jobId;
    this.handlers = handlers || {};
    this.es = null;
    this.closed = false;
    this.reconnectTimer = null;
    this.connect();
  }

  connect() {
    if (this.closed) return;
    if (this.es) {
      this.es.close();
      this.es = null;
    }

    const url = `/api/jobs/${encodeURIComponent(this.jobId)}/events`;
    const es = new EventSource(url);
    this.es = es;

    const handleJson = (cb) => (evt) => {
      if (!cb) return;
      try {
        cb(JSON.parse(evt.data));
      } catch (err) {
        console.warn("Failed to parse SSE payload:", err);
      }
    };

    es.addEventListener("snapshot", handleJson(this.handlers.onSnapshot));
    es.addEventListener("progress", handleJson(this.handlers.onProgress));
    es.addEventListener("status", handleJson(this.handlers.onStatus));
    es.addEventListener("log", handleJson(this.handlers.onLog));

    es.onerror = () => {
      if (this.closed) return;
      es.close();
      this.es = null;
      this.reconnectTimer = setTimeout(() => this.connect(), 2000);
    };
  }

  close() {
    this.closed = true;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.es) {
      this.es.close();
      this.es = null;
    }
  }
}
