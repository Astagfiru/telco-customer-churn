"""Start the local dashboard and open the browser once the server is listening."""
import asyncio
import webbrowser

import uvicorn


class DashboardServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            url = f"http://{self.config.host}:{self.config.port}"
            asyncio.get_running_loop().run_in_executor(None, webbrowser.open, url)


if __name__ == "__main__":
    DashboardServer(uvicorn.Config("app.server:app", host="127.0.0.1", port=8000)).run()
