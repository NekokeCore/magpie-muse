// Mock muse2api for tests and for `magpie provider test` without a real
// account. Run: MOCK_PORT=18699 MOCK_KEY=mock-key node test/mock-upstream.mjs
// It implements just the surface magpie-muse touches.
import { createServer } from "node:http";

export const mockPng = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+h2uoAAAAASUVORK5CYII=";
export const mockVideo = Buffer.from("00000018667479706d703432000000006d70343269736f6d", "hex");

export function startMock({ port = 0, key = "mock-key" } = {}) {
  let nextTaskId = 0;
  const videoRequests = new Map();
  const server = createServer((req, res) => {
    const url = new URL(req.url, "http://127.0.0.1");
    const send = (status, obj, type = "application/json") => {
      res.writeHead(status, { "content-type": type });
      res.end(typeof obj === "string" ? obj : JSON.stringify(obj));
    };
    if (url.pathname === "/readyz") {
      return send(200, { status: "ready", accounts: 1, browser_running: true });
    }
    if (req.headers.authorization !== `Bearer ${key}`) {
      return send(401, { error: { message: "API key 无效或缺失", type: "auth_error", code: 401 } });
    }
    if (url.pathname === "/v1/models") {
      return send(200, {
        object: "list",
        data: ["muse-spark", "muse-image", "muse-video", "muse-image-2.0", "muse-video-2.0"].map(
          (id) => ({ id, object: "model", owned_by: "muse" }),
        ),
      });
    }
    if (url.pathname === "/v1/media/img_mock.png") {
      res.writeHead(200, { "content-type": "image/png" });
      return res.end(Buffer.from(mockPng, "base64"));
    }
    if (/^\/v1\/videos\/task_mock_\d+\/content$/.test(url.pathname)) {
      res.writeHead(200, { "content-type": "video/mp4" });
      return res.end(mockVideo);
    }
    let raw = "";
    req.on("data", (d) => (raw += d));
    req.on("end", () => {
      const body = raw && req.headers["content-type"]?.includes("application/json") ? JSON.parse(raw) : {};
      if (url.pathname === "/v1/chat/completions") {
        if (body.stream) {
          res.writeHead(200, { "content-type": "text/event-stream" });
          const chunk = (content, finish = null) =>
            `data: ${JSON.stringify({
              id: "chatcmpl-mock",
              object: "chat.completion.chunk",
              created: 1,
              model: body.model,
              choices: [{ index: 0, delta: { content }, finish_reason: finish }],
            })}\n\n`;
          res.write(chunk("你好"));
          res.write(chunk("，我是 mock。"));
          res.write(chunk("", "stop"));
          return res.end("data: [DONE]\n\n");
        }
        return send(200, {
          id: "chatcmpl-mock",
          object: "chat.completion",
          created: 1,
          model: body.model,
          choices: [
            { index: 0, message: { role: "assistant", content: "你好，我是 mock。" }, finish_reason: "stop" },
          ],
          usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
        });
      }
      if (["/v1/images/generations", "/v1/images/edits"].includes(url.pathname)) {
        return send(200, {
          created: 1,
          data: [{
            ...(body.response_format === "b64_json" ? { b64_json: mockPng } :
              { url: "https://muse.example.invalid/v1/media/img_mock.png" }),
            kind: "image", revised_prompt: body.prompt,
          }],
        });
      }
      if (url.pathname === "/v1/images/tasks/task_image_mock") {
        return send(200, {
          id: "task_image_mock", status: "completed", result: { url: "/v1/media/img_mock.png" },
          data: [{ url: "/v1/media/img_mock.png" }],
        });
      }
      if (["/v1/videos", "/v1/videos/generations"].includes(url.pathname) && req.method === "POST") {
        const id = `task_mock_${++nextTaskId}`;
        videoRequests.set(id, body);
        return send(200, { id, status: "queued" });
      }
      const video = /^\/v1\/videos\/(?:generations\/)?(task_mock_(?:\d+|legacy|with_model))$/.exec(url.pathname);
      if (video) {
        return send(200, {
          id: video[1],
          ...(video[1] === "task_mock_with_model" ? { model: "muse-video-2.0" } : {}),
          status: "succeeded",
          progress: 100,
          url: "https://muse.example.invalid/v1/media/vid_mock.mp4",
          video: { url: "/v1/media/vid_mock.mp4" },
          result: { url: "/v1/media/vid_mock.mp4", kind: "video" },
          content: { video_url: "/v1/media/vid_mock.mp4" },
        });
      }
      return send(404, { error: { message: "not found", type: "invalid_request_error", code: 404 } });
    });
  });
  return new Promise((resolve) => {
    server.listen(port, "127.0.0.1", () =>
      resolve({ server, port: server.address().port, base: `http://127.0.0.1:${server.address().port}/v1`, videoRequests }),
    );
  });
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const port = Number(process.env.MOCK_PORT || 18699);
  const key = process.env.MOCK_KEY || "mock-key";
  const { base } = await startMock({ port, key });
  console.log(`mock muse2api at ${base} (key: ${key})`);
}
