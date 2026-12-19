// Deploy pre-flight (Pillar C, plan §7.1): static checks on the model file
// that catch the common conversion failures before a vendor compiler runs.

import type { Model } from "@modelvisio/parsers";

export type CheckStatus = "pass" | "warn" | "fail" | "unchecked";

export interface PreflightCheck {
  id: "class-count" | "input-contract" | "static-shapes" | "opset" | "unsupported-ops" | "output-layout" | "calibration" | "precision-risk";
  title: string;
  status: CheckStatus;
  /** What we found in this model, in one or two sentences. */
  finding: string;
  /** Why this check matters, one line. */
  why: string;
  /** What to do about it, when there is something to do. */
  fix?: string;
}

/** Things only the user knows; each check asks once and is otherwise "warn"/"unchecked". */
export interface PreflightAnswers {
  /** Class names the app will use (labels.txt / data.yaml). */
  labels?: string[];
  calibImages?: number;
  calibFromDeploymentCamera?: boolean;
  /** The preprocessing the app applies, when the file does not say. */
  inputContract?: { colour: "RGB" | "BGR"; scale: "0-1" | "0-255" | "mean-std"; layout: "NCHW" | "NHWC" };
}

export interface Target {
  id: string;
  label: string;
  toolchain: "tensorrt" | "hailo-dfc" | "rknn" | "edgetpu" | "openvino";
  /** Device in the hardware catalog (precision, op rules). */
  deviceId: string;
  /** ModelLayer.compIssues target with op rules for this toolchain, if we have them. */
  compatId?: string;
  /** Accepts dynamic input shapes at all (with profiles/reshape). */
  dynamicShapes: boolean;
  /** Always quantizes to INT8 (calibration required). */
  int8Only: boolean;
  /** Runs NMS / data-dependent ops on the accelerator; undefined = no source found. */
  nmsOnDevice?: boolean;
  /** ONNX opset range the converter accepts, when its docs state one. */
  opset?: { min: number; max: number; source: string };
  /** Ultralytics export arguments for this target (docs.ultralytics.com/modes/export). */
  ultralytics: { format: string; name?: string; quantize?: number; note?: string };
}

export interface PreflightContext {
  model: Model;
  target: Target;
  answers: PreflightAnswers;
}

export interface PreflightResult {
  target: Target;
  checks: PreflightCheck[];
  /** Worst status across checks (fail > warn > unchecked > pass). */
  status: CheckStatus;
  /** Ready-to-run export command, when the model is an Ultralytics export. */
  command?: { text: string; notes: string[] };
}
