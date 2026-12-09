import fs from "node:fs"
import path from "node:path"
import type { Connect, Plugin, PreviewServer, ViteDevServer } from "vite"
import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"
import tailwindcss from "@tailwindcss/vite"

/** Active synthetic cohort for Patient Course (must exist under artifacts/raw/). */
const MSP_DATASET = "msp-v-10000"
const mspRoot = path.resolve(import.meta.dirname, `../../artifacts/raw/${MSP_DATASET}`)
const mspMount = `/${MSP_DATASET}`

function serveMspDataset(middlewares: Connect.Server): void {
  middlewares.use(mspMount, (req, res, next) => {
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

function mspStaticPlugin(): Plugin {
  return {
    name: "msp-static",
    configureServer(server: ViteDevServer) {
      if (!fs.existsSync(mspRoot)) {
        console.warn(
          `[msp-static] missing dataset dir: ${mspRoot} (Patient Course will fail)`,
        )
      }
      serveMspDataset(server.middlewares)
    },
    configurePreviewServer(server: PreviewServer) {
      serveMspDataset(server.middlewares)
    },
  }
}

export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
    mspStaticPlugin(),
  ],

  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "./src"),
    },
  },

  define: {
    __MSP_DATASET__: JSON.stringify(MSP_DATASET),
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
