"use client";

import { useMutation } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { toast } from "sonner";
import { PaperGrid } from "@/components/papers/paper-grid";
import { EmptyState } from "@/components/shared/empty-state";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { searchPapers } from "@/lib/api";
import type { Paper } from "@/lib/types";

function SearchPageContent() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const initialQuery = searchParams.get("q") ?? "";

  const [query, setQuery] = useState(initialQuery);
  const [maxResults, setMaxResults] = useState("10");
  const [category, setCategory] = useState("");
  const [sortBy, setSortBy] = useState<"submitted_date" | "relevance">("submitted_date");
  const [results, setResults] = useState<Paper[]>([]);
  const [meta, setMeta] = useState<{ count?: number; stored?: number }>({});

  const searchMutation = useMutation({
    mutationFn: searchPapers,
    onSuccess: (data) => {
      setResults(data.papers ?? []);
      setMeta({ count: data.count, stored: data.stored });
      toast.success(`Found ${data.count} papers (${data.stored} stored)`);
    },
    onError: (err: Error) => toast.error(err.message),
  });

  useEffect(() => {
    if (initialQuery) {
      searchMutation.mutate({
        query: initialQuery,
        max_results: 10,
        sort_by: "submitted_date",
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    router.replace(`/search?q=${encodeURIComponent(query.trim())}`);
    searchMutation.mutate({
      query: query.trim(),
      max_results: parseInt(maxResults, 10),
      category: category || undefined,
      sort_by: sortBy,
    });
  };

  return (
    <div className="mx-auto max-w-4xl space-y-8">
      <div>
        <h1 className="font-heading text-3xl">Search arXiv</h1>
        <p className="mt-2 text-muted-foreground">
          Search, store, and auto-index papers for summarization and recommendations.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="space-y-4 rounded-xl border border-border/60 bg-card/40 p-6"
      >
        <div className="space-y-2">
          <Label htmlFor="query">Search query</Label>
          <Input
            id="query"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="e.g. transformer attention mechanism"
            required
          />
        </div>

        <div className="grid gap-4 sm:grid-cols-3">
          <div className="space-y-2">
            <Label>Max results</Label>
            <Select value={maxResults} onValueChange={(v) => v && setMaxResults(v)}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {["5", "10", "20", "50"].map((n) => (
                  <SelectItem key={n} value={n}>
                    {n}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-2">
            <Label>Category (optional)</Label>
            <Input
              value={category}
              onChange={(e) => setCategory(e.target.value)}
              placeholder="cs.AI"
            />
          </div>

          <div className="space-y-2">
            <Label>Sort by</Label>
            <Select value={sortBy} onValueChange={(v) => v && setSortBy(v as typeof sortBy)}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="submitted_date">Newest first</SelectItem>
                <SelectItem value="relevance">Relevance</SelectItem>
              </SelectContent>
            </Select>
          </div>
        </div>

        <Button type="submit" disabled={searchMutation.isPending}>
          {searchMutation.isPending ? "Searching..." : "Search arXiv"}
        </Button>
      </form>

      {meta.count !== undefined && (
        <p className="text-sm text-muted-foreground">
          Found {meta.count} papers · {meta.stored} stored in library
        </p>
      )}

      {results.length > 0 ? (
        <PaperGrid papers={results} />
      ) : !searchMutation.isPending && searchMutation.isSuccess ? (
        <EmptyState
          icon={Search}
          title="No results"
          description="Try a different query or broaden your search terms."
        />
      ) : null}
    </div>
  );
}

export default function SearchPage() {
  return (
    <Suspense>
      <SearchPageContent />
    </Suspense>
  );
}
