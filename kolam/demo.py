"""
demo.py — Quick demonstration of the Kolam engine.

Run with:  python -m kolam.demo

This creates a few small Kolam patterns, traces their loops,
validates them, renders them, and saves one to JSON.
"""

from kolam.models import KolamGrid, TileType
from kolam.tracer import trace_all_loops
from kolam.validator import validate
from kolam.renderer import render
from kolam.io import save_kolam, load_kolam
import matplotlib.pyplot as plt


def main():
    print("=" * 60)
    print("  Kolam Engine — Phase 1 Demo")
    print("=" * 60)

    # ── Demo 1: Simple 3×3 checkerboard pattern ──
    print("\n📐 Demo 1: 3×3 dots, checkerboard pattern (/ and \\)")
    grid1 = KolamGrid.from_symbols(3, 3, [
        ["/", "\\"],
        ["\\", "/"],
    ], name="checkerboard_3x3")

    print(grid1)
    result1 = validate(grid1)
    print(result1)

    # ── Demo 2: 4×4 all-curves pattern ──
    print("\n📐 Demo 2: 4×4 dots, all CURVE_A tiles")
    grid2 = KolamGrid.from_symbols(4, 4, [
        ["/", "/", "/"],
        ["/", "/", "/"],
        ["/", "/", "/"],
    ], name="all_curve_a_4x4")

    print(grid2)
    result2 = validate(grid2)
    print(result2)

    # ── Demo 3: 5×5 mixed pattern ──
    print("\n📐 Demo 3: 5×5 dots, mixed tile pattern")
    grid3 = KolamGrid.from_symbols(5, 5, [
        ["/", "\\", "/", "\\"],
        ["\\", "/", "\\", "/"],
        ["/", "\\", "/", "\\"],
        ["\\", "/", "\\", "/"],
    ], name="mixed_5x5")

    print(grid3)
    result3 = validate(grid3)
    print(result3)

    # ── Demo 4: Save and reload ──
    print("\n💾 Demo 4: Save to JSON and reload")
    save_kolam(grid3, "output/demo_kolam.json")
    reloaded = load_kolam("output/demo_kolam.json")
    print(f"  Saved and reloaded: {reloaded.name}")
    print(f"  Grid: {reloaded.rows}×{reloaded.cols}, "
          f"tiles match: {reloaded.to_symbol_grid() == grid3.to_symbol_grid()}")

    # ── Render all three ──
    print("\n🎨 Rendering Kolam patterns...")

    fig1 = render(grid1, title="Checkerboard 3×3",
                  show_grid=True, show_tile_labels=True)
    fig1.savefig("output/demo_checkerboard.png", dpi=150,
                 bbox_inches="tight",
                 facecolor=fig1.get_facecolor())

    fig2 = render(grid2, title="All CURVE_A 4×4")
    fig2.savefig("output/demo_all_curve_a.png", dpi=150,
                 bbox_inches="tight",
                 facecolor=fig2.get_facecolor())

    fig3 = render(grid3, title="Mixed 5×5")
    fig3.savefig("output/demo_mixed.png", dpi=150,
                 bbox_inches="tight",
                 facecolor=fig3.get_facecolor())

    print("  Saved: output/demo_checkerboard.png")
    print("  Saved: output/demo_all_curve_a.png")
    print("  Saved: output/demo_mixed.png")

    print("\n✅ Phase 1 demo complete!")
    print(f"  Patterns created: 3")
    print(f"  All valid: {result1.is_valid and result2.is_valid and result3.is_valid}")
    print(f"  Loop counts: {result1.loop_count}, {result2.loop_count}, {result3.loop_count}")

    plt.show()


if __name__ == "__main__":
    main()
