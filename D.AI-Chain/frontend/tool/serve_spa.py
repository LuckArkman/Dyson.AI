import http.server
import socketserver
import os

PORT = 8088
DIRECTORY = os.path.abspath(os.path.join(os.path.dirname(__file__), "../build/web"))

class SPAServer(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def do_GET(self):
        path = self.translate_path(self.path)
        if not os.path.exists(path) and not self.path.startswith("/api"):
            self.path = "/index.html"
        return super().do_GET()

    def end_headers(self):
        # Permissões e CORS para comunicação com localhost:5097 e localhost:5001
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), SPAServer) as httpd:
        print(f"Flutter Web SPA ativo em http://localhost:{PORT}")
        httpd.serve_forever()
