import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { RoleModelEmbed } from "./RoleModelEmbed";
import type { RoleModelEntry } from "../types/api";

const BASE_ENTRY: RoleModelEntry = {
  id: "rm-1",
  boxer_name: "드미트리 비볼",
  style_tags: ["outboxer"],
  skill_tags: ["jab"],
  youtube_video_id: "dQw4w9WgXcQ",
  title: "스텝백과 잽 컨트롤",
  start_sec: 45,
  coaching_focus_ko: "앞발 리듬과 가드 복귀",
  embed_allowed: true,
};

describe("RoleModelEmbed", () => {
  it("renders youtube-nocookie iframe when embed_allowed is true and ID is valid 11-char ID", () => {
    render(<RoleModelEmbed entry={BASE_ENTRY} />);

    const iframe = screen.getByTitle("스텝백과 잽 컨트롤") as HTMLIFrameElement;
    expect(iframe.src).toBe(
      "https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ?start=45&rel=0",
    );

    // Fallback on iframe error
    fireEvent.error(iframe);
    expect(screen.queryByTitle("스텝백과 잽 컨트롤")).not.toBeInTheDocument();
    const link = screen.getByRole("link", { name: /YouTube에서 열기/ });
    expect(link).toHaveAttribute(
      "href",
      "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=45s",
    );
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
  });

  it("renders safe external fallback without iframe when embed_allowed is false", () => {
    render(<RoleModelEmbed entry={{ ...BASE_ENTRY, embed_allowed: false }} />);

    expect(screen.queryByTitle("스텝백과 잽 컨트롤")).not.toBeInTheDocument();
    expect(
      screen.getByText(/임베드 불가 또는 미검증 영상 — 유튜브에서 직접 보기/),
    ).toBeInTheDocument();
    const link = screen.getByRole("link", { name: /YouTube에서 열기/ });
    expect(link).toHaveAttribute(
      "href",
      "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=45s",
    );
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
  });

  it("blocks invalid or XSS youtube_video_id and falls back to safe YouTube search link", () => {
    render(
      <RoleModelEmbed
        entry={{
          ...BASE_ENTRY,
          youtube_video_id: "javascript:alert(1)",
          embed_allowed: true,
        }}
      />,
    );

    expect(document.querySelector("iframe")).toBeNull();
    const link = screen.getByRole("link", { name: /YouTube/ });
    expect(link.getAttribute("href")).toContain(
      "https://www.youtube.com/results?search_query=",
    );
    expect(link.getAttribute("href")).not.toContain("javascript:");
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
  });
});
