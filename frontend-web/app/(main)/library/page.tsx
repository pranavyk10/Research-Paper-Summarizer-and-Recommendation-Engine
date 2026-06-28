"use client";

import { useQuery } from "@tanstack/react-query";
import { BookOpen } from "lucide-react";
import { useState } from "react";
import { PaperGrid } from "@/components/papers/paper-grid";
import { PaperGridSkeleton } from "@/components/papers/paper-skeleton";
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
import { listPapers } from "@/lib/api";

export default function LibraryPage() {
  const [page, setPage] = useState(1);
  const [limit, setLimit] = useState("10");
  const [category, setCategory] = useState("");
  const [sortBy, setSortBy] = useState("-published");

  const skip = (page - 1) * parseInt(limit, 10);

  const libraryQuery = useQuery({
    queryKey: ["papers", "library", page, limit, category, sortBy],
    queryFn: () =>
      listPapers({
        skip,
        limit: parseInt(limit, 10),
        category: category || undefined,
        sort_by: sortBy,
      }),
  });

  const total = libraryQuery.data?.total ?? 0;
  const totalPages = Math.max(1, Math.ceil(total / parseInt(limit, 10)));

  return (
    <div className="mx-auto max-w-4xl space-y-8">
      <div>
        <h1 className="font-heading text-3xl">Paper Library</h1>
        <p className="mt-2 text-muted-foreground">
          Browse papers stored in your local database ({total} total).
        </p>
      </div>

      <div className="grid gap-4 rounded-xl border border-border/60 bg-card/40 p-6 sm:grid-cols-4">
        <div className="space-y-2">
          <Label>Category</Label>
          <Input
            value={category}
            onChange={(e) => {
              setCategory(e.target.value);
              setPage(1);
            }}
            placeholder="cs.AI"
          />
        </div>
        <div className="space-y-2">
          <Label>Per page</Label>
          <Select
            value={limit}
            onValueChange={(v) => {
              if (v) setLimit(v);
              setPage(1);
            }}
          >
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {["10", "20", "50"].map((n) => (
                <SelectItem key={n} value={n}>
                  {n}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        <div className="space-y-2">
          <Label>Sort</Label>
          <Select value={sortBy} onValueChange={(v) => v && setSortBy(v)}>
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="-published">Newest first</SelectItem>
              <SelectItem value="published">Oldest first</SelectItem>
              <SelectItem value="title">Title A–Z</SelectItem>
              <SelectItem value="-title">Title Z–A</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div className="flex items-end">
          <Button
            variant="outline"
            onClick={() => libraryQuery.refetch()}
            disabled={libraryQuery.isFetching}
          >
            {libraryQuery.isFetching ? "Loading..." : "Refresh"}
          </Button>
        </div>
      </div>

      {libraryQuery.isLoading ? (
        <PaperGridSkeleton count={3} />
      ) : libraryQuery.data?.papers?.length ? (
        <>
          <PaperGrid papers={libraryQuery.data.papers} />
          <div className="flex items-center justify-between">
            <Button
              variant="outline"
              disabled={page <= 1}
              onClick={() => setPage((p) => p - 1)}
            >
              Previous
            </Button>
            <span className="text-sm text-muted-foreground">
              Page {page} of {totalPages}
            </span>
            <Button
              variant="outline"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => p + 1)}
            >
              Next
            </Button>
          </div>
        </>
      ) : (
        <EmptyState
          icon={BookOpen}
          title="Library is empty"
          description="Search arXiv to fetch and store papers in your library."
          actionLabel="Search papers"
          onAction={() => (window.location.href = "/search")}
        />
      )}
    </div>
  );
}
