"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FolderOpen, Plus } from "lucide-react";
import Link from "next/link";
import { useState } from "react";
import { toast } from "sonner";
import { EmptyState } from "@/components/shared/empty-state";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { useRequireAuth } from "@/hooks/use-auth";
import { createCollection, listCollections } from "@/lib/api";

export default function CollectionsPage() {
  const { isLoading: authLoading } = useRequireAuth();
  const queryClient = useQueryClient();
  const [newName, setNewName] = useState("");
  const [dialogOpen, setDialogOpen] = useState(false);

  const collectionsQuery = useQuery({
    queryKey: ["collections"],
    queryFn: listCollections,
    enabled: !authLoading,
  });

  const createMutation = useMutation({
    mutationFn: (name: string) => createCollection(name),
    onSuccess: () => {
      toast.success("Collection created");
      setNewName("");
      setDialogOpen(false);
      queryClient.invalidateQueries({ queryKey: ["collections"] });
    },
    onError: (err: Error) => toast.error(err.message),
  });

  if (authLoading) {
    return (
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {[1, 2, 3].map((i) => (
          <Skeleton key={i} className="h-32 rounded-xl" />
        ))}
      </div>
    );
  }

  const collections = collectionsQuery.data?.collections ?? [];

  return (
    <div className="mx-auto max-w-4xl space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="font-heading text-3xl">Collections</h1>
          <p className="mt-2 text-muted-foreground">
            Organize papers for literature surveys and thesis work.
          </p>
        </div>

        <Dialog open={dialogOpen} onOpenChange={setDialogOpen}>
          <DialogTrigger render={<Button><Plus className="h-4 w-4" />New collection</Button>} />
          <DialogContent>
            <DialogHeader>
              <DialogTitle>Create collection</DialogTitle>
            </DialogHeader>
            <div className="space-y-2 py-2">
              <Label htmlFor="name">Name</Label>
              <Input
                id="name"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                placeholder="Thesis, RAG, RL..."
              />
            </div>
            <DialogFooter>
              <Button
                onClick={() => createMutation.mutate(newName.trim())}
                disabled={!newName.trim() || createMutation.isPending}
              >
                Create
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      </div>

      {collectionsQuery.isLoading ? (
        <div className="grid gap-4 sm:grid-cols-2">
          <Skeleton className="h-32 rounded-xl" />
          <Skeleton className="h-32 rounded-xl" />
        </div>
      ) : collections.length ? (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {collections.map((col) => (
            <Link
              key={col.name}
              href={`/collections/${encodeURIComponent(col.name)}`}
              className="rounded-xl border border-border/60 bg-card/40 p-6 transition-all hover:border-primary/30 hover:bg-card/60"
            >
              <FolderOpen className="mb-3 h-8 w-8 text-primary" />
              <h3 className="font-heading text-lg">{col.name}</h3>
              <p className="mt-1 text-sm text-muted-foreground">
                {col.paper_count} paper{col.paper_count !== 1 ? "s" : ""}
              </p>
              <p className="mt-2 text-xs text-muted-foreground">
                Updated {new Date(col.updated_at).toLocaleDateString()}
              </p>
            </Link>
          ))}
        </div>
      ) : (
        <EmptyState
          icon={FolderOpen}
          title="No collections yet"
          description="Create a collection to save papers for your literature survey."
          actionLabel="Create collection"
          onAction={() => setDialogOpen(true)}
        />
      )}
    </div>
  );
}
