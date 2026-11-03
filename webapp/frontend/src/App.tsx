import { useEffect, useState } from "react";
import { api, type Status, type Topic } from "./api";
import { TABS, TopBar, type Tab } from "./components/TopBar";
import { Runs, type Selection } from "./pages/Runs";
import { Solve } from "./pages/Solve";

/** `#/runs?run=…&item=…`: the tab and what it shows, so a link reopens it. */
function readHash(): { tab: Tab; selection: Selection } {
  const [path, query = ""] = window.location.hash.replace(/^#\/?/, "").split("?");
  const tab = (TABS as string[]).includes(path) ? (path as Tab) : "solver";
  const params = new URLSearchParams(query);
  return { tab, selection: { run: params.get("run") ?? undefined, item: params.get("item") ?? undefined } };
}

export function App() {
  const [route, setRoute] = useState(readHash);
  const [topics, setTopics] = useState<Topic[]>([]);
  const [status, setStatus] = useState<Status | null>(null);

  // A link pasted into the same tab changes only the hash: read it again.
  useEffect(() => {
    const onHash = () => setRoute(readHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    api.status().then(setStatus).catch(() => setStatus(null));
    api.topics().then(setTopics).catch(() => setTopics([]));
  }, []);

  const go = (tab: Tab, query = "") => {
    window.location.hash = `#/${tab}${query}`;
  };

  return (
    <div className="min-h-screen">
      <TopBar tab={route.tab} onTab={(tab) => go(tab)} status={status} />
      <main className="mx-auto max-w-7xl px-4 py-10 sm:px-6">
        {route.tab === "solver" ? (
          <Solve status={status} topics={topics} onOpenRun={(run, item) => go("runs", `?run=${encodeURIComponent(run)}&item=${encodeURIComponent(item)}`)} />
        ) : (
          <Runs key={`${route.selection.run}|${route.selection.item}`} initial={route.selection} book={status?.book ?? ""} />
        )}
      </main>
    </div>
  );
}
