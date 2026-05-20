/**
 * AudioWorklet processor: captures mic samples, downsamples to 16 kHz,
 * converts Float32 → Int16 PCM, and posts 100 ms chunks to the main thread.
 *
 * Works even if the AudioContext wasn't created at exactly 16 kHz by using
 * a simple decimation loop (ratio = nativeRate / 16000).
 */
class AudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    // sampleRate is the AudioContext's sample rate (global in worklet scope)
    this._ratio = sampleRate / 16000;
    this._accumulator = 0;
    this._buf = new Float32Array(4096); // ring buffer (float32 at 16 kHz)
    this._len = 0;
    this._chunkSamples = 1600; // 100 ms × 16 kHz
  }

  process(inputs) {
    const input = inputs[0]?.[0];
    if (!input) return true;

    for (let i = 0; i < input.length; i++) {
      this._accumulator += 1;
      if (this._accumulator >= this._ratio) {
        if (this._len < this._buf.length) {
          this._buf[this._len++] = input[i];
        }
        this._accumulator -= this._ratio;
      }
    }

    // Flush full 100 ms chunks
    while (this._len >= this._chunkSamples) {
      const int16 = new Int16Array(this._chunkSamples);
      for (let i = 0; i < this._chunkSamples; i++) {
        const s = Math.max(-1, Math.min(1, this._buf[i]));
        int16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      // Transfer ownership of the buffer — zero-copy to main thread
      this.port.postMessage(int16.buffer, [int16.buffer]);
      this._buf.copyWithin(0, this._chunkSamples, this._len);
      this._len -= this._chunkSamples;
    }

    return true; // keep processor alive
  }
}

registerProcessor("audio-processor", AudioProcessor);
