export type Side = "left" | "right";
export type View = "mirror" | "window";
export interface Point { x: number; y: number }
export interface Point3 extends Point { z: number }
export interface Disc extends Point { r: number }

/**
 * One result of the hand model. Labels can be wrong.
 * `points`: x and y in view units (short side 1, origin top left, already mirrored in `mirror`), z on the same scale
 * as x, as the model gives it (wrist 0, smaller is nearer the camera).
 * `world`: metres around the hand's centre, x mirrored like `points`, y down, z smaller is nearer the camera. It may be
 * an empty array when the model gave none.
 */
export interface Detection { t: number; hands: { label: Side; score: number; points: Point3[]; world: Point3[] }[] }

export type Pose = "two" | "crossed" | "vee" | "open" | "other";
/** One of the person's hands, cleaned up. */
export interface Hand {
  side: Side; pose: Pose;
  straight: { thumb: boolean; index: boolean; middle: boolean; ring: boolean; little: boolean };
  points: Point[];            // 21, filtered
  palm: Point; index: Point; middle: Point; tip: Point;  // tip lies between index and middle fingertips
  size: number;               // wrist to middle knuckle
  aim: Point3;                // unit vector along the two fingers; z > 0 points at the camera
  unseen: number;             // ms since the camera last really saw it
}

export interface Force extends Disc { power: number; born: number }       // power 0..1
export interface Shot { from: Disc; to: Disc; born: number; lasts: number; goes: "at-camera" | "aside" | "away" }
export type Phase = "looking" | "calling" | "joining" | "holding" | "released" | "healing";
export type Happening = "blue" | "red" | "touch" | "impact" | "purple" | "ready" | "release" | "landed" | "lost" | "wrong" | "healed";

/** Everything the picture, the sound and the page need. Made by the ritual, read by all others. */
export interface Scene {
  t: number; view: View; phase: Phase; hands: Hand[];
  blue: Force | null; red: Force | null; purple: Force | null;
  joined: number;             // 0..1, can go back down
  aim: Disc | null;           // where Purple would go
  ready: boolean;             // fingers crossed, waiting to be uncrossed
  asOne: boolean;             // the two hands are together and the camera cannot tell them apart; Purple waits until they part
  reopen: boolean;            // both forces are called but the hands must first be seen apart (open V, or hands moved away from each other)
  releasable: boolean;        // Purple has been held clear for 400 ms: opening the hand, or crossing and uncrossing, now lets it go
  shot: Shot | null;          // from the release until the room has healed
  happened: Happening[];      // since the previous step
}
