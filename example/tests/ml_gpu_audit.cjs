const { app, BrowserWindow } = require("electron");
const path = require("node:path");
const net = require("node:net");

app.commandLine.appendSwitch("enable-unsafe-webgpu");
app.commandLine.appendSwitch("disable-renderer-backgrounding");

let server;
let win;
app
  .whenReady()
  .then(async () => {
    const { createServer } = await import("vite");
    const probe = net.createServer();
    await new Promise((resolve) => probe.listen(0, "127.0.0.1", resolve));
    const free_port = probe.address().port;
    await new Promise((resolve) => probe.close(resolve));
    server = await createServer({
      root: path.resolve(__dirname, "../.."),
      configFile: false,
      publicDir: false,
      define: { __DEV__: "false" },
      cacheDir: ".vite-ml-audit",
      optimizeDeps: { noDiscovery: true, include: [] },
      server: { host: "127.0.0.1", port: free_port, strictPort: true },
      plugins: [
        {
          name: "ml-audit-page",
          configureServer(vite) {
            vite.middlewares.use("/__ml_audit", (_req, res) => {
              res.setHeader("Content-Type", "text/html");
              res.setHeader(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; connect-src 'self' ws://127.0.0.1:*"
              );
              res.end("<!doctype html><title>WebGPU ML audit</title>");
            });
          },
        },
      ],
    });
    await server.listen();
    const port = server.httpServer.address().port;
    win = new BrowserWindow({ show: false, webPreferences: { backgroundThrottling: false } });
    win.webContents.on("console-message", (details) => {
      if (details.level === "error" || details.level === "warning") console.error(details.message);
    });
    await win.loadURL(`http://127.0.0.1:${port}/__ml_audit`);
    const result = await win.webContents.executeJavaScript(
      'globalThis.__DEV__ = false; import("/example/tests/ml_gpu_browser.js").then(m => m.run_gpu_audit())'
    );
    console.log(JSON.stringify(result, null, 2));
    await server.close();
    win.destroy();
    app.exit(0);
  })
  .catch(async (error) => {
    console.error(error);
    try {
      await server?.close();
    } catch {}
    win?.destroy();
    app.exit(1);
  });
