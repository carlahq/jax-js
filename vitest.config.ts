import { defineConfig } from "vitest/config";

export default defineConfig({
  oxc: {
    target: "es2025",
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
    setupFiles: ["test/setup.ts"],
    passWithNoTests: true,
  },
});
