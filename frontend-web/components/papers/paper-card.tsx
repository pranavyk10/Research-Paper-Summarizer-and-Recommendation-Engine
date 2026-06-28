"use client";

import { motion } from "framer-motion";
import {
  ExternalLink,
  FileText,
  Sparkles,
  Target,
} from "lucide-react";
import Link from "next/link";
import { CategoryBadge } from "@/components/papers/category-badge";
import { SaveToCollectionButton } from "@/components/collections/save-to-collection-button";
import { buttonVariants } from "@/components/ui/button";
import type { Paper } from "@/lib/types";
import { cn } from "@/lib/utils";

interface PaperCardProps {
  paper: Paper;
  score?: number;
  rank?: number;
  showActions?: boolean;
  className?: string;
  index?: number;
}

export function PaperCard({
  paper,
  score,
  rank,
  showActions = true,
  className,
  index = 0,
}: PaperCardProps) {
  const authors =
    paper.authors.length > 3
      ? `${paper.authors.slice(0, 3).join(", ")} et al.`
      : paper.authors.join(", ");
  const published = paper.published?.slice(0, 10) ?? "";

  return (
    <motion.article
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, delay: index * 0.05 }}
      className={cn(
        "group rounded-xl border border-border/60 bg-card/40 p-5 backdrop-blur-sm transition-all hover:border-primary/30 hover:bg-card/70 hover:shadow-lg hover:shadow-primary/5",
        className,
      )}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <Link
            href={`/papers/${paper.arxiv_id}`}
            className="font-heading text-lg font-semibold leading-snug hover:text-primary"
          >
            {paper.title}
          </Link>
          <p className="mt-1 text-sm text-muted-foreground">{authors}</p>
          <p className="mt-1 text-xs text-muted-foreground">{published}</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {rank !== undefined && (
            <span className="rounded-full bg-muted px-2.5 py-0.5 text-xs font-medium">
              #{rank}
            </span>
          )}
          {score !== undefined && (
            <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-semibold text-emerald-400">
              {(score * 100).toFixed(1)}% match
            </span>
          )}
        </div>
      </div>

      <div className="mt-3 flex flex-wrap gap-1.5">
        {paper.categories?.slice(0, 4).map((cat) => (
          <CategoryBadge key={cat} category={cat} />
        ))}
      </div>

      <p className="mt-3 line-clamp-3 text-sm leading-relaxed text-muted-foreground">
        {paper.abstract}
      </p>

      {paper.summary && (
        <div className="mt-3 rounded-lg border-l-4 border-emerald-500/50 bg-muted/30 px-3 py-2 text-sm">
          <span className="text-xs font-medium text-emerald-400">Cached summary</span>
          <p className="mt-1 line-clamp-2 text-muted-foreground">{paper.summary}</p>
        </div>
      )}

      {showActions && (
        <div className="mt-4 flex flex-wrap gap-2">
          <Link
            href={`/papers/${paper.arxiv_id}`}
            className={buttonVariants({ variant: "outline", size: "sm" })}
          >
            View details
          </Link>
          <Link
            href={`/summarize/${paper.arxiv_id}`}
            className={buttonVariants({ variant: "outline", size: "sm" })}
          >
            <Sparkles className="h-3.5 w-3.5" />
            Summarize
          </Link>
          <Link
            href={`/recommend?paper_id=${paper.arxiv_id}`}
            className={buttonVariants({ variant: "outline", size: "sm" })}
          >
            <Target className="h-3.5 w-3.5" />
            Similar
          </Link>
          <SaveToCollectionButton arxivId={paper.arxiv_id} />
          {paper.pdf_url && (
            <a
              href={paper.pdf_url}
              target="_blank"
              rel="noopener noreferrer"
              className={buttonVariants({ variant: "ghost", size: "sm" })}
            >
              <FileText className="h-3.5 w-3.5" />
              PDF
              <ExternalLink className="h-3 w-3" />
            </a>
          )}
        </div>
      )}
    </motion.article>
  );
}
