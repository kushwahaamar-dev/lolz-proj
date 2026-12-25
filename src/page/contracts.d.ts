import type { Detection, Scene, View } from "../types";

/** What the page needs from the parts other people wrote. The files themselves are the truth; this is what main.js uses. */
export interface Tracker {
  load(progress: (fraction: number, stage?: "download" | "warm-up") => void): Promise<void>;
  /** undefined: nothing new to say. null: the model looked and saw no hands. */
  detect(video: HTMLVideoElement, t: number): Promise<Detection | null | undefined> | Detection | null | undefined;
  close(): void;
}
export interface Stage {
  draw(scene: Scene, picture: CanvasImageSource): unknown;
  resize(): void;
  set(options: { flashes?: boolean; quality?: "auto" | 0 | 1 | 2 | 3 }): void;
  reset?(): void;
  dispose?(): void;
}
export interface Sound {
  start(): Promise<void> | void;
  follow(scene: Scene): void;
  set(on: boolean): void;
  stop(): void;
  stream: MediaStream | null;
}
export interface Take {
  begin(): boolean | void;
  end(): Promise<Blob | null>;
  drop(): void;
  forget(): void;
  save(): Promise<"shared" | "downloaded" | "cancelled" | "nothing">;
  readonly supported: boolean;
  readonly last: { url: string } | null;
}
export interface Parts {
  createTracker(view: View): Tracker;
  createStage(canvas: HTMLCanvasElement): Stage;
  createSound(): Sound;
  createTake(canvas: HTMLCanvasElement, sound: MediaStream | null): Take;
}
