import type { Detection, Scene, View } from "../types";

/** What the page expects of the parts other people write. Their files are loaded by main.js. */
export interface Tracker {
  load(progress: (fraction: number) => void): Promise<void>;
  detect(video: HTMLVideoElement, t: number): Promise<Detection | null> | Detection | null;
  close(): void;
}
export interface Stage {
  draw(scene: Scene, picture: CanvasImageSource): void;
  resize(): void;
  set(options: { flashes?: boolean; quality?: number }): void;
}
export interface Sound {
  start(): Promise<void> | void;
  follow(scene: Scene): void;
  set(on: boolean): void;
  stop(): void;
  stream: MediaStream | null;
}
export interface Take {
  begin(): void;
  end(): Promise<Blob>;
  drop(): void;
}
export interface Parts {
  createTracker(view: View): Tracker;
  createStage(canvas: HTMLCanvasElement): Stage;
  createSound(): Sound;
  createTake(canvas: HTMLCanvasElement, stream: MediaStream | null): Take;
}
