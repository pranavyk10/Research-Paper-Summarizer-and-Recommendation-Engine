"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ExternalLink,
  FileText,
  Loader2,
  Sparkles,
  Target,
} from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { toast } from "sonner";
import { CategoryBadge } from "@/components/papers/category-badge";
import { FaithfulnessBadge } from "@/components/papers/faithfulness-badge";
import { PaperGrid } from "@/components/papers/paper-grid";
import { SaveToCollectionButton } from "@/components/collections/save-to-collection-button";
import { PaperGridSkeleton } from "@/components/papers/paper-skeleton";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { getPaper, indexPaper } from "@/lib/api";
import { Markdown } from "@/components/shared/markdown";

export default function PaperDetailPage() {
  const params = useParams();
  const arxivId = params.arxivId as string;
  const queryClient = useQueryClient();

  const paperQuery = useQuery({
    queryKey: ["paper", arxivId],
    queryFn: () => getPaper(arxivId, true),
  });

  const indexMutation = useMutation({
    mutationFn: () => indexPaper(arxivId),
    onSuccess: (data) => {
      toast.success(data.message || "Paper indexed successfully");
      queryClient.invalidateQueries({ queryKey: ["paper", arxivId] });
    },
    onError: (err: Error) => toast.error(err.message),
  });

  if (paperQuery.isLoading) {
    return <PaperGridSkeleton count={1} />;
  }

  if (paperQuery.isError || !paperQuery.data?.paper) {
    return (
      <div className="mx-auto max-w-2xl text-center py-16">
        <h1 className="font-heading text-2xl">Paper not found</h1>
        <p className="mt-2 text-muted-foreground">
          Search for this paper first to add it to the library.
        </p>
        <Button className="mt-6" nativeButton={false} render={<Link href="/search" />}>
          Search arXiv
        </Button>
      </div>
    );
  }

  const { paper, index_status, chunk_count, cached_summaries, recommendations_preview } =
    paperQuery.data;
  const recommendations = recommendations_preview ?? [];
  const recPapers = recommendations
    .map((r) => r.paper)
    .filter((p): p is NonNullable<typeof p> => Boolean(p));

  return (
    <div className="mx-auto max-w-4xl space-y-8">
      <header className="space-y-4">
        <div className="flex flex-wrap gap-2">
          {paper.categories?.map((cat) => (
            <CategoryBadge key={cat} category={cat} />
          ))}
        </div>
        <h1 className="font-heading text-3xl leading-tight md:text-4xl">{paper.title}</h1>
        <p className="text-muted-foreground">{paper.authors?.join(", ")}</p>
        <p className="text-sm text-muted-foreground">
          Published {paper.published?.slice(0, 10)} · arXiv:{paper.arxiv_id}
        </p>

        <div className="flex flex-wrap items-center gap-3">
          {index_status && (
            <Badge variant="outline">
              Index: {index_status} ({chunk_count ?? 0} chunks)
            </Badge>
          )}
          <Button
            variant="outline"
            size="sm"
            onClick={() => indexMutation.mutate()}
            disabled={indexMutation.isPending}
          >
            {indexMutation.isPending ? (
              <Loader2 className="animate-spin" />
            ) : null}
            Index paper
          </Button>
          <SaveToCollectionButton arxivId={paper.arxiv_id} />
          <Button variant="outline" size="sm" nativeButton={false} render={<Link href={`/summarize/${paper.arxiv_id}`} />}>
            <Sparkles className="h-4 w-4" />
            Summarize
          </Button>
          <Button variant="outline" size="sm" nativeButton={false} render={<Link href={`/recommend?paper_id=${paper.arxiv_id}`} />}>
            <Target className="h-4 w-4" />
            Find similar
          </Button>
          {paper.pdf_url && (
            <Button variant="ghost" size="sm" nativeButton={false} render={<a href={paper.pdf_url} target="_blank" rel="noopener noreferrer" />}>
              <FileText className="h-4 w-4" />
              PDF
              <ExternalLink className="h-3 w-3" />
            </Button>
          )}
        </div>
      </header>

      <Tabs defaultValue="abstract">
        <TabsList>
          <TabsTrigger value="abstract">Abstract</TabsTrigger>
          <TabsTrigger value="summaries">Summaries</TabsTrigger>
          <TabsTrigger value="similar">Similar papers</TabsTrigger>
        </TabsList>

        <TabsContent value="abstract" className="mt-4">
          <div className="rounded-xl border border-border/60 bg-card/40 p-6 leading-relaxed">
            {paper.abstract}
          </div>
        </TabsContent>

        <TabsContent value="summaries" className="mt-4 space-y-4">
          {cached_summaries?.length ? (
            cached_summaries.map((s) => (
              <div
                key={`${s.mode}-${s.max_words}`}
                className="rounded-xl border border-border/60 bg-card/40 p-6"
              >
                <div className="mb-3 flex items-center gap-2">
                  <Badge variant="secondary">{s.mode}</Badge>
                  <span className="text-sm text-muted-foreground">{s.max_words} words</span>
                </div>
                <Markdown content={s.summary} className="leading-relaxed" />
              </div>
            ))
          ) : (
            <div className="rounded-xl border border-dashed border-border/60 p-8 text-center">
              <p className="text-muted-foreground">No summaries generated yet.</p>
              <Button className="mt-4" nativeButton={false} render={<Link href={`/summarize/${paper.arxiv_id}`} />}>
                Generate summary
              </Button>
            </div>
          )}
        </TabsContent>

        <TabsContent value="similar" className="mt-4">
          {recPapers.length ? (
            <PaperGrid
              papers={recPapers}
              scores={Object.fromEntries(recommendations.map((r) => [r.paper_id, r.score]))}
              ranks={Object.fromEntries(recommendations.map((r) => [r.paper_id, r.rank]))}
            />
          ) : (
            <p className="text-muted-foreground">No recommendations available yet.</p>
          )}
        </TabsContent>
      </Tabs>

      {paper.summary && (
        <div className="rounded-xl border-l-4 border-emerald-500/50 bg-card/40 p-6">
          <div className="mb-2 flex items-center gap-2">
            <span className="text-sm font-medium text-emerald-400">Abstract summary</span>
            <FaithfulnessBadge />
          </div>
          <Markdown content={paper.summary} className="leading-relaxed" />
        </div>
      )}
    </div>
  );
}
