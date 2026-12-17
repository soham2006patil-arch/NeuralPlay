import { trainNet } from "../algorithms/network";
self.onmessage = (e) => {
  try {
    postMessage({ frames: trainNet(e.data.data, e.data.config, true) });
  } catch (error) {
    postMessage({
      error:
        error instanceof Error
          ? error.message
          : "Unable to train this network.",
    });
  }
};
