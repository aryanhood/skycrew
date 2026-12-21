import type {
  AuditEntry,
  AuditVerification,
  GeofencePolygon,
  HealthStatus,
  MetricsSnapshot,
  MissionRecord,
  PlanCheckResponse,
  RagAnswer,
  SitePreset,
} from "./types";

const API_KEY_STORAGE = "skycrew_api_key";

export function getStoredApiKey(): string {
  return localStorage.getItem(API_KEY_STORAGE) || "";
}

export function setStoredApiKey(key: string): void {
  const trimmed = key.trim();
  if (trimmed) {
    localStorage.setItem(API_KEY_STORAGE, trimmed);
  } else {
    localStorage.removeItem(API_KEY_STORAGE);
  }
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function req<T>(path: string, init?: RequestInit, requireAuth = true): Promise<T> {
  const headers = new Headers(init?.headers || {});
  if (!(init?.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  if (requireAuth) {
    const key = getStoredApiKey();
    if (key) {
      headers.set("X-API-Key", key);
    }
  }
  const res = await fetch(path, { ...init, headers });
  if (!res.ok) {
    const text = await res.text();
    let msg = text || `HTTP ${res.status}`;
    try {
      const parsed = JSON.parse(text);
      if (parsed && typeof parsed.detail === "string") {
        msg = parsed.detail;
      }
    } catch {
      // keep raw text
    }
    throw new ApiError(res.status, msg);
  }
  const contentType = res.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    return res.json() as Promise<T>;
  }
  return (await res.text()) as unknown as T;
}

export const api = {
  getHealth: () => req<HealthStatus>("/health", undefined, false),
  checkAuth: () => req<{ authenticated: boolean; version: string }>("/auth/check"),

  listSites: () => req<SitePreset[]>("/sites"),
  saveSite: (site: SitePreset) =>
    req<SitePreset>("/sites", { method: "POST", body: JSON.stringify(site) }),
  activateSite: (siteId: string) =>
    req<SitePreset>(`/sites/${encodeURIComponent(siteId)}/activate`, { method: "POST" }),
  addNfz: (siteId: string, nfz: GeofencePolygon) =>
    req<SitePreset>(`/sites/${encodeURIComponent(siteId)}/nfz`, {
      method: "POST",
      body: JSON.stringify(nfz),
    }),
  deleteNfz: (siteId: string, nfzName: string) =>
    req<SitePreset>(
      `/sites/${encodeURIComponent(siteId)}/nfz/${encodeURIComponent(nfzName)}`,
      { method: "DELETE" }
    ),

  planAndCheck: (body: {
    instruction: string;
    site_id?: string;
    battery_pct?: number;
    wind_mps?: number;
  }) =>
    req<PlanCheckResponse>("/missions/plan-and-check", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  startMission: (body: {
    instruction: string;
    site_id?: string;
    image_base64?: string;
    min_battery_rth?: number;
  }) =>
    req<{ mission_id: string; status: string; poll_url: string }>("/missions", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  getMission: (missionId: string) =>
    req<MissionRecord>(`/missions/${encodeURIComponent(missionId)}`),

  listMissions: (limit = 50, siteId?: string) =>
    req<MissionRecord[]>(
      `/missions?limit=${limit}${siteId ? `&site_id=${encodeURIComponent(siteId)}` : ""}`
    ),

  decideMission: (missionId: string, approved: boolean) =>
    req<{ mission_id: string; status: string; approved: boolean }>(
      `/missions/${encodeURIComponent(missionId)}/decision`,
      { method: "POST", body: JSON.stringify({ approved }) }
    ),

  exportMission: (missionId: string, fmt: "qgc" | "wpl" | "geojson" | "ros2") =>
    req<unknown>(`/missions/${encodeURIComponent(missionId)}/export/${fmt}`),

  querySops: (query: string, top_k = 5) =>
    req<RagAnswer>("/sops/query", {
      method: "POST",
      body: JSON.stringify({ query, top_k }),
    }),

  listAuditLedger: (limit = 100) => req<AuditEntry[]>(`/audit/ledger?limit=${limit}`),
  verifyAudit: () => req<AuditVerification>("/audit/verify"),
  getMetrics: () => req<MetricsSnapshot>("/metrics"),
};
