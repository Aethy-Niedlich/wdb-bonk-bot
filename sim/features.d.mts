export declare const WIDTH: number;
export declare const HEIGHT: number;
export declare const HALF_W: number;
export declare const HALF_H: number;
export declare const LEFT_WALL_X: number;
export declare const RIGHT_WALL_X: number;
export declare const FLOOR_Y: number;
export declare const GOAL_Y: number;
export declare const PLAYER_MAX_V: number;
export declare const BALL_MAX_V: number;
export declare const TEAM_RED: number;
export declare const TEAM_BLUE: number;
export declare const LEFT: number;
export declare const RIGHT: number;
export declare const UP: number;
export declare const DOWN: number;
export declare const HEAVY: number;
export declare const GRAPPLE: number;
export declare const ACTION_TABLE: number[];
export declare const OBS_SIZE: number;

export interface DiscState {
  x: number;
  y: number;
  xv: number;
  yv: number;
  team: number;
  alive: boolean;
  heavy: boolean;
  stamina: number;
  grappleMs: number;
  onFloor: boolean;
  holdingBall: boolean;
  rope?: [number, number] | null;
}

export interface WdbState {
  ball: { x: number; y: number; xv: number; yv: number };
  discs: Record<string, DiscState>;
  ftu: number;
  fte?: number;
  scores?: number[];
}

export declare function bitsToActionIndex(bits: number): number;
export declare function mirrorBits(bits: number): number;
export declare function buildObs(
  state: WdbState,
  selfId: number,
  oppId: number | null,
  mirror: boolean,
  lastSentBits?: number, ctx?: { zb?: number } | null): Float32Array;
