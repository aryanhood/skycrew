import { useState } from "react";
import { Check, MapPin, Plus, Trash2 } from "lucide-react";
import { api } from "../api";
import type { SitePreset } from "../types";
import { AirspaceMap } from "./AirspaceMap";

interface SitesViewProps {
  sites: SitePreset[];
  onRefresh: () => Promise<void>;
  onToast: (msg: string) => void;
}

export function SitesView({ sites, onRefresh, onToast }: SitesViewProps) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [nfzName, setNfzName] = useState("Temporary Crane NFZ");
  const [offsetNorthM, setOffsetNorthM] = useState(60);
  const [offsetEastM, setOffsetEastM] = useState(60);
  const [radiusM, setRadiusM] = useState(35);
  const [error, setError] = useState<string | null>(null);

  const selected =
    sites.find((s) => s.site_id === selectedId) || sites.find((s) => s.is_active) || sites[0] || null;

  const handleActivate = async (siteId: string) => {
    setError(null);
    try {
      await api.activateSite(siteId);
      await onRefresh();
      onToast(`Activated site ${siteId}`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleAddNfz = async () => {
    if (!selected || !nfzName.trim()) return;
    setError(null);
    const home = selected.airspace.home;
    const dLat = (m: number) => (m / 6371000) * (180 / Math.PI);
    const dLon = (m: number) =>
      (m / (6371000 * Math.cos((home.lat * Math.PI) / 180))) * (180 / Math.PI);
    const cLat = home.lat + dLat(offsetNorthM);
    const cLon = home.lon + dLon(offsetEastM);
    const rLat = dLat(radiusM);
    const rLon = dLon(radiusM);

    try {
      await api.addNfz(selected.site_id, {
        name: nfzName.trim(),
        vertices: [
          { lat: Number((cLat - rLat).toFixed(7)), lon: Number((cLon - rLon).toFixed(7)) },
          { lat: Number((cLat - rLat).toFixed(7)), lon: Number((cLon + rLon).toFixed(7)) },
          { lat: Number((cLat + rLat).toFixed(7)), lon: Number((cLon + rLon).toFixed(7)) },
          { lat: Number((cLat + rLat).toFixed(7)), lon: Number((cLon - rLon).toFixed(7)) },
        ],
      });
      await onRefresh();
      onToast(`Added NFZ '${nfzName.trim()}'`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRemoveNfz = async (name: string) => {
    if (!selected) return;
    setError(null);
    try {
      await api.deleteNfz(selected.site_id, name);
      await onRefresh();
      onToast(`Removed NFZ '${name}'`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="mission-grid">
      <div className="panel-stack">
        <div className="card">
          <div className="card-header">
            <h2>
              <MapPin size={17} /> Operational Sites &amp; Presets
            </h2>
            <span className="pill pill-neutral">{sites.length} sites</span>
          </div>

          <div className="site-list">
            {sites.map((site) => (
              <div
                key={site.site_id}
                className={`site-card ${selected?.site_id === site.site_id ? "site-selected" : ""}`}
                onClick={() => setSelectedId(site.site_id)}
              >
                <div className="site-card-top">
                  <div>
                    <strong>{site.name}</strong>
                    <div className="muted">
                      {site.region} · {site.industry}
                    </div>
                  </div>
                  {site.is_active ? (
                    <span className="pill pill-ok">
                      <Check size={12} /> ACTIVE
                    </span>
                  ) : (
                    <button
                      type="button"
                      className="btn-xs"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleActivate(site.site_id);
                      }}
                    >
                      Activate
                    </button>
                  )}
                </div>
                <p className="site-desc">{site.description}</p>
                <div className="chip-row">
                  <span className="pill pill-neutral mono">
                    {site.airspace.home.lat.toFixed(4)}, {site.airspace.home.lon.toFixed(4)}
                  </span>
                  <span className="pill pill-neutral">
                    {site.airspace.no_fly_zones.length} NFZs
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="panel-stack">
        {selected && (
          <>
            <div className="card">
              <div className="card-header">
                <h2>{selected.name} — Airspace Preview</h2>
                <span className="mono muted">{selected.site_id}</span>
              </div>
              <AirspaceMap airspace={selected.airspace} />
            </div>

            <div className="card">
              <div className="card-header">
                <h2>No-Fly Zones (NFZ)</h2>
              </div>
              {error && <div className="alert-error">{error}</div>}

              <div className="checks-list">
                {selected.airspace.no_fly_zones.map((nfz) => (
                  <div key={nfz.name} className="check-row">
                    <span>{nfz.name}</span>
                    <span className="muted">{nfz.vertices.length} vertices</span>
                    <button
                      type="button"
                      className="btn-xs btn-xs-danger"
                      onClick={() => handleRemoveNfz(nfz.name)}
                    >
                      <Trash2 size={12} /> Remove
                    </button>
                  </div>
                ))}
                {selected.airspace.no_fly_zones.length === 0 && (
                  <p className="muted">No exclusion zones configured.</p>
                )}
              </div>

              <div className="nfz-form">
                <h3>Add Rectangular NFZ (meters from Home)</h3>
                <div className="form-split">
                  <input
                    type="text"
                    className="input-text"
                    value={nfzName}
                    onChange={(e) => setNfzName(e.target.value)}
                    placeholder="NFZ Name"
                  />
                  <input
                    type="number"
                    className="input-text"
                    value={offsetNorthM}
                    onChange={(e) => setOffsetNorthM(Number(e.target.value))}
                    placeholder="North (m)"
                    title="North offset (m)"
                  />
                  <input
                    type="number"
                    className="input-text"
                    value={offsetEastM}
                    onChange={(e) => setOffsetEastM(Number(e.target.value))}
                    placeholder="East (m)"
                    title="East offset (m)"
                  />
                  <input
                    type="number"
                    className="input-text"
                    value={radiusM}
                    onChange={(e) => setRadiusM(Number(e.target.value))}
                    placeholder="Half-size (m)"
                    title="Half-size (m)"
                  />
                </div>
                <button type="button" className="btn btn-secondary" onClick={handleAddNfz}>
                  <Plus size={15} /> Add NFZ Polygon
                </button>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
