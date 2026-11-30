import type { NextConfig } from "next";

const config: NextConfig = {
  devIndicators: false,
  experimental: {
    useTypeScriptCli: false,
    workerThreads: true,
    webpackBuildWorker: false,
  },
};

export default config;
