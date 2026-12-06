import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  base: "/northgate-quant-fullstack/",
  plugins: [react()],
  server: { port: 5173 },
});
