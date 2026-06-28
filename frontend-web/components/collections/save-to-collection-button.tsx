"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FolderPlus } from "lucide-react";
import Link from "next/link";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { addPaperToCollection, listCollections } from "@/lib/api";
import { useAuthStore } from "@/store/auth-store";

interface SaveToCollectionButtonProps {
  arxivId: string;
}

export function SaveToCollectionButton({ arxivId }: SaveToCollectionButtonProps) {
  const { isAuthenticated } = useAuthStore();
  const queryClient = useQueryClient();

  const collectionsQuery = useQuery({
    queryKey: ["collections"],
    queryFn: listCollections,
    enabled: isAuthenticated,
  });

  const addMutation = useMutation({
    mutationFn: (name: string) => addPaperToCollection(name, arxivId),
    onSuccess: () => {
      toast.success("Paper saved to collection");
      queryClient.invalidateQueries({ queryKey: ["collections"] });
    },
    onError: (err: Error) => toast.error(err.message),
  });

  if (!isAuthenticated) return null;

  const collections = collectionsQuery.data?.collections ?? [];

  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        render={<Button variant="outline" size="sm" />}
      >
        <FolderPlus className="h-3.5 w-3.5" />
        Save
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start">
        {collections.length === 0 ? (
          <DropdownMenuItem disabled>No collections yet</DropdownMenuItem>
        ) : (
          collections.map((col) => (
            <DropdownMenuItem
              key={col.name}
              onClick={() => addMutation.mutate(col.name)}
            >
              {col.name} ({col.paper_count})
            </DropdownMenuItem>
          ))
        )}
        <DropdownMenuSeparator />
        <DropdownMenuItem render={<Link href="/collections" />}>
          Manage collections
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
