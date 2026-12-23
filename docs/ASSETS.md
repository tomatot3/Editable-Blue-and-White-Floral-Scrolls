# Layouts, image pairs and adapter

[Download the adapter and training pairs](https://github.com/tomatot3/Editable-Blue-and-White-Floral-Scrolls/releases/tag/v1.0.0)

## File layout

Use the two attachments independently. To use the default paths, copy the top-level folders beside `code/`.

```text
model/
  blue_scroll.safetensors
data/
  pairs.csv
  train/
    path/       <id>.png
    flower/     <id>.png
    target/     <id>.png and <id>.txt
```

The model file is the final rank-16 LoRA for FLUX.2 [klein] 4B Base. It contains the adapter only. At inference, the ordered controls are the path map followed by the flower map. The sampler uses 50 steps, guidance 4.0 and an empty negative prompt. The map renderer and supplied examples work without the model file.

## Image pairs

Each training example connects one layout with one blue-and-white rendering. The layout is represented by two RGB maps in the same coordinate frame. The path map uses blue for the vine, green for the flower supports, orange for primary side branches and cyan for their children. The flower map uses pink ellipses and repeats the green supports at the same positions. The three adjacent repeats are stored together.

The reference renderings are generated design images. The original collection combines images from StructVine with additional and redrawn renderings. The edited layouts have their own reference images. All three inputs for a given ID share the same dimensions.

| Field in pairs.csv | Meaning |
| --- | --- |
| id | Release identifier and file stem shared by the three images and the caption |
| prototype | One of SW1-A, SW1-B, SW1-C, SW2-A, SW3-A or SW3-B |
| edit | base (733), reconnect (44), move (48) or branch (43) |
| parent_id | Source pair for an edit, empty for a base pair |
| structvine_id | Original StructVine asset from which the layout was derived |
| donor_id | Pair supplying a replacement side branch group, when applicable |

## Editing

`configs/layouts.csv` identifies the 733 base structures and groups structures with the same vine. The numbers in the vine column are group identifiers. Geometry is read from the original StructVine directory, using the full asset ID. The optional editor constructs one feasible change at a time.

| Operation | Retained structure | Candidate change | Prototypes |
| --- | --- | --- | --- |
| reconnect | Vine, flower and contact point | Relocate the root along the vine and rebuild the support | SW1-A, SW1-B, SW3-A |
| move | Vine, root and flower size | Shift one flower and rebuild its support | SW3-A, SW3-B |
| branch | Vine, flowers and supports | Substitute one primary branch together with its child branches from another layout on the same vine | All six |

The geometry routines reject crossings and inadequate clearance across repeat boundaries. The source frame stays fixed. For two-flower units, `--prefer 1` tries the second support first. Some structures have no admissible change. A different source or candidate order can lead to a different valid edit. The attachment contains the selected image pairs.

To render your own layout, use a StructVine `render_input.svg` with the `backbone`, `flower_support`, `branches` and `flower_anchor` layers and the original role colors. An empty support layer is valid for SW2-A. Keep the three repeats and view box when editing. The image pair generator reads the geometry of the SVG, including the ellipse coordinates.
