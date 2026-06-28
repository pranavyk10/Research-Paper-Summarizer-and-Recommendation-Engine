import React from "react";

interface MarkdownProps {
  content: string;
  className?: string;
}

export function Markdown({ content, className = "" }: MarkdownProps) {
  if (!content) return null;

  // Split content into paragraphs/blocks by double newlines or more
  const blocks = content.split(/\n\n+/);

  const parseInline = (text: string): React.ReactNode[] => {
    // Parse bold (**bold**), italic (*italic*), and inline code (`code`)
    const regex = /(\*\*.*?\*\*|\*.*?\*|`.*?`)/g;
    const parts = text.split(regex);

    return parts.map((part, index) => {
      if (part.startsWith("**") && part.endsWith("**")) {
        return <strong key={index} className="font-bold">{part.slice(2, -2)}</strong>;
      }
      if (part.startsWith("*") && part.endsWith("*")) {
        return <em key={index} className="italic">{part.slice(1, -1)}</em>;
      }
      if (part.startsWith("`") && part.endsWith("`")) {
        return (
          <code key={index} className="rounded bg-muted px-1.5 py-0.5 font-mono text-sm">
            {part.slice(1, -1)}
          </code>
        );
      }
      return part;
    });
  };

  return (
    <div className={`space-y-4 ${className}`}>
      {blocks.map((block, blockIdx) => {
        const lines = block
          .split("\n")
          .map((line) => line.trim())
          .filter(Boolean);

        if (lines.length === 0) return null;

        // Check if this block is an unordered list
        if (
          lines.every(
            (line) =>
              line.startsWith("-") ||
              line.startsWith("*") ||
              line.startsWith("•")
          )
        ) {
          return (
            <ul key={blockIdx} className="list-disc pl-6 space-y-2">
              {lines.map((line, lineIdx) => {
                // Remove list marker
                const cleanLine = line.replace(/^[-*•]\s*/, "");
                return <li key={lineIdx}>{parseInline(cleanLine)}</li>;
              })}
            </ul>
          );
        }

        // Check if this block is an ordered list
        if (lines.every((line) => /^\d+\.\s+/.test(line))) {
          return (
            <ol key={blockIdx} className="list-decimal pl-6 space-y-2">
              {lines.map((line, lineIdx) => {
                // Remove numbering marker
                const cleanLine = line.replace(/^\d+\.\s+/, "");
                return <li key={lineIdx}>{parseInline(cleanLine)}</li>;
              })}
            </ol>
          );
        }

        // Default: paragraph. Render multi-line paragraphs with <br />
        return (
          <p key={blockIdx} className="leading-relaxed">
            {lines.map((line, lineIdx) => (
              <React.Fragment key={lineIdx}>
                {lineIdx > 0 && <br />}
                {parseInline(line)}
              </React.Fragment>
            ))}
          </p>
        );
      })}
    </div>
  );
}
