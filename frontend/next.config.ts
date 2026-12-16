import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // A live monitoring dashboard: every response is request-time data, nothing is cached.
  cacheComponents: false,
  partialPrefetching: false,
  poweredByHeader: false,
  // The Docker image sets NEXT_OUTPUT=standalone for a minimal runtime bundle; locally
  // `next start` is used, which does not combine with standalone output.
  output: process.env.NEXT_OUTPUT === "standalone" ? "standalone" : undefined,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
