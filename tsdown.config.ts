import { defineConfig, type UserConfig } from "tsdown";

const watchMode = process.env.TSDOWN_WATCH_MODE === "1";

const opts: UserConfig = {
  target: "es2025",
  deps: {
    neverBundle: (id: string) => {
      // Externalize all imports by default, except for runtime helpers generated
      // by the compiler / bundler toolchain.
      if (id.startsWith("@oxc-project/runtime")) return false;
      return Boolean(id.match(/^[^./]/));
    },
  },
  format: ["cjs", "esm"],
  platform: "browser",
  dts: {
    // Without newContext, dts generation in watch mode has trouble updating
    // when files are changed.
    // https://github.com/rolldown/tsdown/issues/396
    newContext: true,
  },
  checks: {
    // Hide warnings about dts generation taking a long time.
    pluginTimings: false,
  },
};

export default defineConfig([
  {
    name: "jax",
    ...opts,
    watch: watchMode && "src",
  },
] as UserConfig[]);
