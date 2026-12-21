export interface GeoPoint {
  lat: number;
  lon: number;
}

export interface Waypoint extends GeoPoint {
  alt_m: number;
  speed_mps: number;
  action: "TRANSIT" | "INSPECT" | "HOVER";
}

export interface GeofencePolygon {
  name: string;
  vertices: GeoPoint[];
}

export interface AirspaceConfig {
  site_name: string;
  home: GeoPoint;
  boundary: GeofencePolygon;
  no_fly_zones: GeofencePolygon[];
  max_alt_m: number;
  high_risk_alt_m: number;
  min_battery_pct: number;
  high_risk_battery_pct: number;
  max_wind_mps: number;
}

export interface SitePreset {
  site_id: string;
  name: string;
  region: string;
  industry: string;
  description: string;
  airspace: AirspaceConfig;
  sample_instructions: string[];
  is_active: boolean;
}

export interface MissionPlan {
  mission_id: string;
  instruction: string;
  waypoints: Waypoint[];
  sop_citations: string[];
  rationale: string;
}

export interface SafetyCheckItem {
  rule: string;
  passed: boolean;
  severity: "BLOCK" | "HIGH_RISK" | "INFO";
  detail: string;
}

export interface SafetyDecision {
  approved_to_fly: boolean;
  requires_human_approval: boolean;
  risk_level: "LOW" | "HIGH" | "BLOCKED";
  total_distance_m: number;
  min_nfz_clearance_m: number | null;
  checks: SafetyCheckItem[];
  blocking_reasons: string[];
  high_risk_reasons: string[];
}

export interface PerceptionFinding {
  image_name: string;
  summary: string;
  detected_objects: string[];
  anomaly_detected: boolean;
  severity: "NONE" | "LOW" | "MEDIUM" | "HIGH";
  confidence: number;
  recommended_action: string;
}

export interface FlightEvent {
  timestamp?: string;
  stage: string;
  detail?: string;
  [key: string]: unknown;
}

export interface FlightLog {
  mission_id?: string;
  outcome?: string;
  rth_triggered?: boolean;
  rth_reason?: string | null;
  max_alt_reached_m?: number;
  events?: FlightEvent[];
  [key: string]: unknown;
}

export interface MissionRecord {
  mission_id: string;
  site_id?: string;
  instruction: string;
  status: string;
  created_at: string;
  updated_at: string;
  planner_tools?: Array<Record<string, unknown>> | null;
  plan?: MissionPlan | null;
  safety?: SafetyDecision | null;
  interrupt_payload?: Record<string, unknown> | null;
  human_approved?: boolean | null;
  flight_log?: FlightLog | null;
  perception?: PerceptionFinding | null;
  langsmith_run_id?: string | null;
  langsmith_trace_url?: string | null;
  error?: string | null;
}

export interface PlanCheckResponse {
  mission_id: string;
  site_id: string;
  planner_tools: Array<Record<string, unknown>>;
  plan: MissionPlan;
  safety: SafetyDecision;
}

export interface RagAnswer {
  query: string;
  answer: string;
  citations: string[];
  retrieved_sources: string[];
  abstained: boolean;
  latency_ms: number;
  input_tokens?: number | null;
  output_tokens?: number | null;
}

export interface AuditEntry {
  seq: number;
  timestamp: string;
  event_type: string;
  mission_id: string | null;
  actor: string;
  detail: Record<string, unknown>;
  prev_hash: string;
  entry_hash: string;
}

export interface AuditVerification {
  valid: boolean;
  checked_entries: number;
  head_hash: string;
  broken_seq: number | null;
  reason?: string;
}

export interface HealthStatus {
  status: string;
  version: string;
  rss_mb: number;
}

export interface MetricsSnapshot {
  rss_mb: number;
  llm_requests?: number;
  total_input_tokens?: number;
  total_output_tokens?: number;
  total_estimated_usd?: number;
  by_component?: Record<string, unknown>;
  [key: string]: unknown;
}
