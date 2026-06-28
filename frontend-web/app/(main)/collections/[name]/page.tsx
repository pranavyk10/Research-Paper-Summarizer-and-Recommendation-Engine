"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, Trash2 } from "lucide-react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { toast } from "sonner";
import { PaperGrid } from "@/components/papers/paper-grid";
import { PaperGridSkeleton } from "@/components/papers/paper-skeleton";
import { Button } from "@/components/ui/button";
import { useRequireAuth } from "@/hooks/use-auth";
import {
  deleteCollection,
  exportCollection,
  getCollection,
  removePaperFromCollection,
} from "@/lib/api";
import type { Paper } from "@/lib/types";

export default function CollectionDetailPage() {
  const params = useParams();
  const name = decodeURIComponent(params.name as string);
  const router = useRouter();
  const { isLoading: authLoading } = useRequireAuth();
  const queryClient = useQueryClient();

  const collectionQuery = useQuery({
    queryKey: ["collection", name],
    queryFn: () => getCollection(name),
    enabled: !authLoading,
  });

  const removeMutation = useMutation({
    mutationFn: (arxivId: string) => removePaperFromCollection(name, arxivId),
    onSuccess: () => {
      toast.success("Paper removed");
      queryClient.invalidateQueries({ queryKey: ["collection", name] });
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const deleteMutation = useMutation({
    mutationFn: () => deleteCollection(name),
    onSuccess: () => {
      toast.success("Collection deleted");
      router.push("/collections");
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const exportMutation = useMutation({
    mutationFn: () => exportCollection(name),
    onSuccess: (data) => {
      const blob = new Blob([data.content], { type: "text/markdown" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${name}.md`;
      a.click();
      URL.revokeObjectURL(url);
      toast.success("Exported as Markdown");
    },
    onError: (err: Error) => toast.error(err.message),
  });

  if (authLoading || collectionQuery.isLoading) {
    return <PaperGridSkeleton count={2} />;
  }

  const papers: Paper[] =
    collectionQuery.data?.papers
      ?.map((p) => p.paper)
      .filter((p): p is Paper => Boolean(p)) ?? [];

  return (
    <div className="mx-auto max-w-4xl space-y-8">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <Link href="/collections" className="text-sm text-primary hover:underline">
            ← Collections
          </Link>
          <h1 className="mt-2 font-heading text-3xl">{name}</h1>
          <p className="mt-1 text-muted-foreground">
            {collectionQuery.data?.paper_count ?? 0} papers
          </p>
        </div>
        <div className="flex gap-2">
          <Button
            variant="outline"
            onClick={() => exportMutation.mutate()}
            disabled={exportMutation.isPending}
          >
            <Download className="h-4 w-4" />
            Export MD
          </Button>
          <Button
            variant="destructive"
            onClick={() => deleteMutation.mutate()}
            disabled={deleteMutation.isPending}
          >
            <Trash2 className="h-4 w-4" />
            Delete
          </Button>
        </div>
      </div>

      {papers.length ? (
        <div className="space-y-4">
          <PaperGrid papers={papers} />
          <p className="text-xs text-muted-foreground">
            To remove a paper, open its detail page or use the API. Quick remove:
          </p>
          <div className="flex flex-wrap gap-2">
            {papers.map((p) => (
              <Button
                key={p.arxiv_id}
                variant="ghost"
                size="sm"
                onClick={() => removeMutation.mutate(p.arxiv_id)}
              >
                Remove {p.arxiv_id}
              </Button>
            ))}
          </div>
        </div>
      ) : (
        <p className="text-center text-muted-foreground py-12">
          No papers in this collection. Save papers from search or library results.
        </p>
      )}
    </div>
  );
}
