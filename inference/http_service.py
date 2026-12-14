"""HTTP adapter for one W1 policy. No robot hardware connections."""

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import threading

from server import arguments, load_policy, PolicyService


def make_handler(service, profile):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, obj):
            body = json.dumps(obj, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                return self.reply(404, {"error": "Unknown endpoint"})
            self.reply(
                200,
                {
                    "profile": profile,
                    "busy": lock.locked(),
                    "rtc": service.metadata["rtc"],
                    "ready": True,
                },
            )

        def do_POST(self):
            if self.path != "/infer":
                return self.reply(404, {"error": "Unknown endpoint"})
            if not lock.acquire(blocking=False):
                return self.reply(409, {"error": "Policy busy"})
            try:
                self.connection.settimeout(5)
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 8 * 1024 * 1024:
                    return self.reply(413, {"error": "Invalid body size"})
                data = json.loads(self.rfile.read(n))
                if not isinstance(data, dict) or data.get("profile") != profile:
                    return self.reply(400, {"error": "Wrong model profile"})
                if data.get("__image_encoding__") not in ("jpeg", "png"):
                    return self.reply(400, {"error": "Expected jpeg or png"})
                obs = {
                    k: data[k]
                    for k in ("observation/state", "prompt", "__image_encoding__")
                }
                if "rtc_prefix_actions" in data:
                    obs["rtc_prefix_actions"] = data["rtc_prefix_actions"]
                for key in (
                    "observation/image",
                    "observation/left_wrist_image",
                    "observation/right_wrist_image",
                ):
                    obs[key] = base64.b64decode(data[key], validate=True)
                output = service.infer(obs)
                self.reply(
                    200, {"profile": profile, "actions": output["actions"].tolist()}
                )
            except (KeyError, ValueError, TypeError, TimeoutError):
                self.reply(400, {"error": "Invalid observation or action block"})
            except Exception:
                logging.exception("Policy failure")
                self.reply(500, {"error": "Inference failed"})
            finally:
                lock.release()

    return Handler


if __name__ == "__main__":
    args, settings = arguments()
    if settings is not None:
        if args.dry_run:
            print(json.dumps(settings, indent=2))
        else:
            if settings["rtc"] != "prefix":
                raise SystemExit("HTTP supports prefix RTC profiles only")
            policy, metadata = load_policy(args, settings)
            handler = make_handler(PolicyService(policy, metadata), args.profile)
            with ThreadingHTTPServer((args.host, args.port), handler) as httpd:
                print("Serving", args.profile, httpd.server_address, flush=True)
                httpd.serve_forever()
