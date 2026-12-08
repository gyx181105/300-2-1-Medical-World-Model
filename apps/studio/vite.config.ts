import fs from "node:fs"
import path from "node:path"
import type { Connect, Plugin, PreviewServer, ViteDevServer } from "vite"
import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"
import tailwindcss from "@tailwindcss/vite"

const mspRoot = path.resolve(import.meta.dirname, "../../artifacts/msp-v02")

function serveMspV02(
  middlewares: Connect.Server,
): void {
  middlewares.use("/msp-v02", (req, res, next) => {
    const raw = (req.url ?? "/").split("?")[0] || "/"
    const relative = decodeURIComponent(raw.replace(/^\/+/, ""))
    if (!relative || relative.includes("..")) {
      next()
      return
    }

    const file = path.resolve(mspRoot, relative)
    if (!file.startsWith(mspRoot + path.sep) && file !== mspRoot) {
      res.statusCode = 403
      res.end("Forbidden")
      return
    }

    if (!fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      next()
      return
    }

    res.setHeader("Content-Type", "application/json; charset=utf-8")
    fs.createReadStream(file).pipe(res)
  })
}

function mspV02StaticPlugin(): Plugin {
  return {
    name: "msp-v02-static",
    configureServer(server: ViteDevServer) {
      serveMspV02(server.middlewares)
    },
    configurePreviewServer(server: PreviewServer) {
      serveMspV02(server.middlewares)
    },
  }
}

export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
    mspV02StaticPlugin(),
  ],

  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "./src"),
    },
  },

  server: {
    host: "127.0.0.1",
    port: 5173,
    fs: {
      allow: [path.resolve(import.meta.dirname, "../..")],
    },

    proxy: {
      "/api": {
        target: "http://127.0.0.1:8001",
        changeOrigin: true,
      },
      "/health": {
        target: "http://127.0.0.1:8001",
        changeOrigin: true,
      },
    },
  },
})
