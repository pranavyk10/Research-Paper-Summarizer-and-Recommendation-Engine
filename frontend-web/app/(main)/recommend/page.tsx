"use client";

import { useMutation } from "@tanstack/react-query";
import { Target } from "lucide-react";
import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { toast } from "sonner";
import { PaperGrid } from "@/components/papers/paper-grid";
import { EmptyState } from "@/components/shared/empty-state";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { getRecommendations } from "@/lib/api";
import type { Paper, RecommendationItem } from "@/lib/types";
import { sliderFirst } from "@/lib/utils";

function RecommendPageContent() {
  const searchParams = useSearchParams();
  const initialPaperId = searchParams.get("paper_id") ?? "";

  const [mode, setMode] = useState<"text" | "paper">(
    initialPaperId ? "paper" : "text",
  );
  const [query, setQuery] = useState("");
  const [paperId, setPaperId] = useState(initialPaperId);
  const [k, setK] = useState(10);
  const [category, setCategory] = useState("");
  const [minDate, setMinDate] = useState("");
  const [recommendations, setRecommendations] = useState<RecommendationItem[]>([]);
  const [queryInfo, setQueryInfo] = useState<Record<string, unknown>>({});

  const recommendMutation = useMutation({
    mutationFn: getRecommendations,
    onSuccess: (data) => {
      setRecommendations(data.recommendations ?? []);
      setQueryInfo(data.query_info ?? {});
      toast.success(`Found ${data.recommendations?.length ?? 0} recommendations`);
    },
    onError: (err: Error) => toast.error(err.message),
  });

  useEffect(() => {
    if (initialPaperId) {
      recommendMutation.mutate({
        paper_id: initialPaperId,
        k: 10,
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const filters: Record<string, string> = {};
    if (category) filters.category = category;
    if (minDate) filters.date_from = minDate;

    if (mode === "text" && !query.trim()) {
      toast.error("Enter a search query");
      return;
    }
    if (mode === "paper" && !paperId.trim()) {
      toast.error("Enter an arXiv ID");
      return;
    }

    recommendMutation.mutate({
      k,
      query: mode === "text" ? query.trim() : undefined,
      paper_id: mode === "paper" ? paperId.trim() : undefined,
      filters: Object.keys(filters).length ? filters : undefined,
    });
  };

  const papers = recommendations
    .map((r) => r.paper)
    .filter((p): p is Paper => Boolean(p));

  const scores = Object.fromEntries(recommendations.map((r) => [r.paper_id, r.score]));
  const ranks = Object.fromEntries(recommendations.map((r) => [r.paper_id, r.rank]));

  return (
    <div className="mx-auto max-w-4xl space-y-8">
      <div>
        <h1 className="font-heading text-3xl">Recommendations</h1>
        <p className="mt-2 text-muted-foreground">
          Find semantically similar papers using FAISS embeddings and MMR diversification.
        </p>
      </div>

      <Tabs value={mode} onValueChange={(v) => setMode(v as "text" | "paper")}>
        <TabsList>
          <TabsTrigger value="text">By description</TabsTrigger>
          <TabsTrigger value="paper">By paper ID</TabsTrigger>
        </TabsList>

        <form
          onSubmit={handleSubmit}
          className="mt-4 space-y-4 rounded-xl border border-border/60 bg-card/40 p-6"
        >
          <TabsContent value="text" className="mt-0 space-y-2">
            <Label>Describe the papers you want</Label>
            <Input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="e.g. diffusion models for image generation"
            />
          </TabsContent>

          <TabsContent value="paper" className="mt-0 space-y-2">
            <Label>arXiv ID</Label>
            <Input
              value={paperId}
              onChange={(e) => setPaperId(e.target.value)}
              placeholder="2301.00001"
            />
          </TabsContent>

          <div className="space-y-3">
            <Label>Number of results: {k}</Label>
            <Slider value={[k]} onValueChange={(v) => setK(sliderFirst(v))} min={1} max={20} step={1} />
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div className="space-y-2">
              <Label>Category filter</Label>
              <Input
                value={category}
                onChange={(e) => setCategory(e.target.value)}
                placeholder="cs.LG"
              />
            </div>
            <div className="space-y-2">
              <Label>Min date</Label>
              <Input
                type="date"
                value={minDate}
                onChange={(e) => setMinDate(e.target.value)}
              />
            </div>
          </div>

          <Button type="submit" disabled={recommendMutation.isPending}>
            {recommendMutation.isPending ? "Finding..." : "Get recommendations"}
          </Button>
        </form>
      </Tabs>

      {Object.keys(queryInfo).length > 0 && (
        <p className="text-sm text-muted-foreground">
          Query type: {String(queryInfo.query_type ?? "semantic")} ·{" "}
          Avg score:{" "}
          {recommendations.length
            ? (
                recommendations.reduce((a, r) => a + r.score, 0) / recommendations.length
              ).toFixed(3)
            : "—"}
        </p>
      )}

      {papers.length > 0 ? (
        <PaperGrid papers={papers} scores={scores} ranks={ranks} />
      ) : recommendMutation.isSuccess ? (
        <EmptyState
          icon={Target}
          title="No recommendations"
          description="Try a different query or ensure papers are indexed."
        />
      ) : null}
    </div>
  );
}

export default function RecommendPage() {
  return (
    <Suspense>
      <RecommendPageContent />
    </Suspense>
  );
}
