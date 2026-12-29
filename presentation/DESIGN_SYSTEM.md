# Design System — DyG-MF Slide Deck (v3.0 · `ui-ux-pro-max` × `shadcn/ui`)

Hệ thống thiết kế v3.0 hợp nhất hướng dẫn từ hai skill:
- **`ui-ux-pro-max`** (`nextlevelbuilder/ui-ux-pro-max-skill`): chọn phong cách **`Swiss Modernism 2.0`**, bảng màu gốc học thuật, quy tắc biểu đồ đa chuỗi, thang chữ và danh mục kiểm định UX/accessibility.
- **`shadcn/ui`** (`shadcn-ui/ui`): kiến trúc **semantic tokens theo cặp `name` / `name-foreground` dùng OKLCH**, thang `--radius` chuẩn style **`nova`** kết hợp phân cấp tiêu đề kiểu **`sera`**, và danh mục component primitives có cấu trúc rõ ràng (`Card`, `Badge`, `Table`, `Alert`, `Separator`, `Progress`, `Button`, `Chart`).

> **Phạm vi tài liệu:** đây là nguồn chuẩn thiết kế cho [DyG-MF.html](file:///C:/Users/Admin/Documents/Projects/DyG-MF/presentation/DyG-MF.html) (slide deck HTML tự chứa `1280 × 720 px`, có thể triển khai bằng CSS thuần hoặc ánh xạ thẳng sang Tailwind v4 `@theme inline` + `shadcn/ui`). Bản v3.0 này thay thế bản Editorial Monograph v2.0.

---

## 1. Tổng quan & Chuỗi suy luận (`ui-ux-pro-max × shadcn/ui`)

| Chiều thiết kế | Nguồn truy vấn / quyết định | Kết quả áp dụng cho DyG-MF |
|---|---|---|
| **Style** | `ui-ux-pro-max --design-system` | **`Swiss Modernism 2.0`** — lưới mô-đun, tỷ lệ toán học, phẳng sạch, tối giản, tương phản cao (`risk:low`, hỗ trợ Light & Dark) |
| **Geometry** | `shadcn/ui` style picker | **`nova`** (viền mảnh `1px`, padding gọn, radius `6–8px`, hạn chế đổ bóng) kết hợp heading Serif kiểu **`sera`** cho slide học thuật |
| **Tone phân tách** | Cấu trúc bài báo & tái lập | **Paper (`1–7f`, `09`):** dải nhấn `--primary` (`#1E3A5F`, Navy). **Kiểm chứng nhóm (`8A–8E`):** dải nhấn `--group` (`#0F766E`, Deep Teal) |
| **Typography** | `ui-ux-pro-max --domain typography` + `google-fonts` | Đề xuất gốc: `Crimson Pro` + `Atkinson Hyperlegible`. Đã kiểm tra `google-fonts.csv`: **`Crimson Pro`** và **`JetBrains Mono`** có subset `vietnamese`; **`Atkinson Hyperlegible` thiếu `vietnamese`** → thay body bằng **`Be Vietnam Pro`** (Rank 105, thiết kế riêng cho tiếng Việt) |
| **Charting** | `ui-ux-pro-max --domain chart` | Line chart (`< 1.000 điểm`: SVG), giới hạn `≤ 6` chuỗi, **không phân biệt chỉ bằng màu** (bắt buộc kiểu nét + marker + nhãn cuối đường + bảng đối chiếu) |
| **Theming** | `shadcn/ui` (`customization.md`, `stacks/shadcn.csv`) | Định nghĩa đầy đủ **cả `:root` (Light) lẫn `.dark` / `.slide-cover` (Dark)** bằng **OKLCH**, kèm chú thích Hex để dùng trực tiếp trong SVG và kiểm định WCAG |

### Nguồn truy vấn đã chạy (`search.py`, không dùng `--persist`)
1. `"academic research presentation data visualization analytics minimal editorial slide deck" --design-system -p "DyG-MF Slide Deck"`
2. `"card table badge alert chart theme tokens typography" --stack shadcn`
3. `"badge alert card separator progress" --stack shadcn`
4. `"data visualization multi-series line bar academic" --domain chart`
5. `"editorial academic clean sans mono readable" --domain typography`
6. `"Crimson Pro Newsreader Atkinson Hyperlegible Be Vietnam Pro Inter JetBrains Mono" --domain google-fonts`
7. `"accessibility contrast readability print" --domain ux`

---

## 2. Hệ Semantic Color Tokens chuẩn `shadcn/ui`

Mọi thành phần chỉ dùng **semantic tokens** theo quy ước `name` (nền) / `name-foreground` (chữ/icon trên nền đó), không viết mã màu thô rải rác trong markup.

### 2.1. CSS Variables (`:root` — Light Mode cho slide nội dung)

```css
:root {
  /* Shell & Surfaces */
  --background: oklch(0.984 0.003 247.9);         /* #F8FAFC — nền Swiss Slate 50 */
  --foreground: oklch(0.208 0.040 265.8);         /* #0F172A — chữ chính */
  --card: oklch(1.000 0 0);                       /* #FFFFFF — thẻ, bảng, khung SVG/ảnh PNG */
  --card-foreground: oklch(0.208 0.040 265.8);    /* #0F172A */
  --popover: oklch(1.000 0 0);                    /* #FFFFFF */
  --popover-foreground: oklch(0.208 0.040 265.8); /* #0F172A */

  /* Brand & Structural */
  --primary: oklch(0.346 0.074 256.0);            /* #1E3A5F — Navy (Paper, w/o SEU, CTA) */
  --primary-foreground: oklch(1.000 0 0);         /* #FFFFFF */
  --secondary: oklch(0.372 0.039 257.3);          /* #334155 — Slate 700 */
  --secondary-foreground: oklch(1.000 0 0);       /* #FFFFFF */
  --muted: oklch(0.947 0.011 256.7);              /* #E9EEF5 — header bảng, hộp mã/công thức */
  --muted-foreground: oklch(0.446 0.037 257.3);   /* #475569 — chú thích, footer */
  --accent: oklch(0.929 0.013 255.5);             /* #E2E8F0 — hover nhẹ */
  --accent-foreground: oklch(0.208 0.040 265.8);  /* #0F172A */

  /* Semantic Extensions (DyG-MF) */
  --destructive: oklch(0.535 0.203 27.6);         /* #C81E1E — nhấn DyG-MF / kết quả sai khác */
  --destructive-foreground: oklch(1.000 0 0);     /* #FFFFFF */
  --dygmf-soft: oklch(0.971 0.013 17.4);          /* #FEF2F2 — nền hàng bảng DyG-MF */
  --group: oklch(0.511 0.086 186.4);              /* #0F766E — phần Kiểm chứng & biến thể nhóm */
  --group-foreground: oklch(1.000 0 0);           /* #FFFFFF */
  --group-soft: oklch(0.980 0.019 180.3);         /* #ECFDF9 — nền hàng bảng / badge nhóm */
  --warning: oklch(0.555 0.146 49.0);             /* #B45309 — MF thường / lưu ý giới hạn */
  --warning-foreground: oklch(1.000 0 0);         /* #FFFFFF */
  --warning-soft: oklch(0.987 0.021 95.3);        /* #FFFBEB — nền Alert giới hạn */

  /* Borders & Focus */
  --border: oklch(0.929 0.013 255.5);             /* #E2E8F0 — hairline mặc định */
  --input: oklch(0.869 0.020 252.9);              /* #CBD5E1 — viền đậm Booktabs / input */
  --ring: oklch(0.346 0.074 256.0);               /* #1E3A5F — focus indicator */

  /* Data Visualization (5 series chuẩn) */
  --chart-1: oklch(0.535 0.203 27.6);             /* #C81E1E — DyG-MF */
  --chart-2: oklch(0.511 0.086 186.4);            /* #0F766E — Biến thể nhóm (PPMI bỏ t+1, prev_seu) */
  --chart-3: oklch(0.346 0.074 256.0);            /* #1E3A5F — w/o SEU / Paper primary */
  --chart-4: oklch(0.555 0.146 49.0);             /* #B45309 — MF thường / baseline phụ */
  --chart-5: oklch(0.554 0.041 257.4);            /* #64748B — Tham chiếu phụ / w/o BR nét đứt */

  /* Radius Scale (style nova) */
  --radius: 0.5rem;                               /* 8px — base radius */
  --radius-sm: calc(var(--radius) - 4px);         /* 4px — code pill, tag nhỏ */
  --radius-md: calc(var(--radius) - 2px);         /* 6px — button, badge vuông, callout */
  --radius-lg: var(--radius);                     /* 8px — Card, khung biểu đồ, Table shell */
  --radius-xl: calc(var(--radius) + 4px);         /* 12px — container đặc biệt */
  --radius-pill: 9999px;                          /* Badge pill, thanh Progress */
}
```

### 2.2. `.dark` / `.slide-cover` (Dark Mode & Slide Bìa)

Theo quy tắc `shadcn` (`stacks/shadcn.csv`: định nghĩa đầy đủ token OKLCH cho `.dark`, không dùng HSL rời rạc):

```css
.dark,
.slide-cover {
  --background: oklch(0.200 0.040 259.8);         /* #0B1628 */
  --foreground: oklch(0.984 0.003 247.9);         /* #F8FAFC */
  --card: oklch(0.251 0.047 257.9);               /* #132238 */
  --card-foreground: oklch(0.984 0.003 247.9);    /* #F8FAFC */
  --popover: oklch(0.251 0.047 257.9);            /* #132238 */
  --popover-foreground: oklch(0.984 0.003 247.9); /* #F8FAFC */
  --primary: oklch(0.929 0.013 255.5);            /* #E2E8F0 */
  --primary-foreground: oklch(0.208 0.040 265.8); /* #0F172A */
  --secondary: oklch(0.279 0.037 260.0);          /* #1E293B */
  --secondary-foreground: oklch(0.968 0.007 247.9); /* #F1F5F9 */
  --muted: oklch(0.279 0.037 260.0);              /* #1E293B */
  --muted-foreground: oklch(0.869 0.020 252.9);   /* #CBD5E1 */
  --accent: oklch(0.346 0.074 256.0);             /* #1E3A5F */
  --accent-foreground: oklch(0.984 0.003 247.9);  /* #F8FAFC */
  --destructive: oklch(0.711 0.166 22.2);         /* #F87171 */
  --destructive-foreground: oklch(0.208 0.040 265.8); /* #0F172A */
  --group: oklch(0.855 0.125 181.1);              /* #5EEAD4 */
  --group-foreground: oklch(0.200 0.040 259.8);   /* #0B1628 */
  --warning: oklch(0.837 0.164 84.4);             /* #FBBF24 */
  --warning-foreground: oklch(0.208 0.040 265.8); /* #0F172A */
  --border: oklch(0.326 0.050 257.9);             /* #24354E */
  --input: oklch(0.372 0.039 257.3);              /* #334155 */
  --ring: oklch(0.711 0.035 256.8);               /* #94A3B8 */
}
```

### 2.3. Ánh xạ Tailwind v4 (`@theme inline`) — dùng nếu chuyển sang project `shadcn/ui`

```css
@theme inline {
  --color-background: var(--background);
  --color-foreground: var(--foreground);
  --color-card: var(--card);
  --color-card-foreground: var(--card-foreground);
  --color-primary: var(--primary);
  --color-primary-foreground: var(--primary-foreground);
  --color-secondary: var(--secondary);
  --color-secondary-foreground: var(--secondary-foreground);
  --color-muted: var(--muted);
  --color-muted-foreground: var(--muted-foreground);
  --color-accent: var(--accent);
  --color-accent-foreground: var(--accent-foreground);
  --color-destructive: var(--destructive);
  --color-destructive-foreground: var(--destructive-foreground);
  --color-group: var(--group);
  --color-group-foreground: var(--group-foreground);
  --color-warning: var(--warning);
  --color-warning-foreground: var(--warning-foreground);
  --color-border: var(--border);
  --color-input: var(--input);
  --color-ring: var(--ring);
  --color-chart-1: var(--chart-1);
  --color-chart-2: var(--chart-2);
  --color-chart-3: var(--chart-3);
  --color-chart-4: var(--chart-4);
  --color-chart-5: var(--chart-5);
  --font-serif: 'Crimson Pro', Georgia, 'Times New Roman', serif;
  --font-sans: 'Be Vietnam Pro', 'Segoe UI', system-ui, sans-serif;
  --font-mono: 'JetBrains Mono', 'Cascadia Code', Consolas, monospace;
}
```

### 2.4. Bảng kiểm định WCAG 2.2 AA (`palette_audit.py` — `0` lỗi nền)

| Cặp màu | Tương phản (CR) | Ngưỡng | Trạng thái |
|---|---:|---:|---|
| `--foreground` (`#0F172A`) trên `--background` (`#F8FAFC`) | `17,06` | `≥ 4,5` | Đạt |
| `--secondary` (`#334155`) trên `#F8FAFC` | `9,90` | `≥ 4,5` | Đạt |
| `--muted-foreground` (`#475569`) trên `#F8FAFC` | `7,24` | `≥ 4,5` | Đạt |
| `--primary` (`#1E3A5F`) trên `#F8FAFC` / `--primary-foreground` (`#FFF`) | `10,99` / `11,50` | `≥ 4,5` | Đạt |
| `--destructive` (`#C81E1E`) trên `#F8FAFC` / `#FEF2F2` / `#FFF` | `5,48` / `5,24` / `5,74` | `≥ 4,5` | Đạt |
| `--group` (`#0F766E`) trên `#F8FAFC` / `#ECFDF9` / `#FFF` | `5,23` / `5,21` / `5,47` | `≥ 4,5` | Đạt |
| `--warning` (`#B45309`) trên `#F8FAFC` / `#FFFBEB` / `#FFF` | `4,80` / `4,84` / `5,02` | `≥ 4,5` | Đạt |
| **Biểu đồ `--chart-1..5` trên `--card` (`#FFFFFF`)** | `4,76 – 11,50` | `≥ 3,0` | **Đạt (`0/5` trượt)** |
| **Dark / Cover trên `#0B1628`:** `#F8FAFC` / `#CBD5E1` / `#F87171` / `#5EEAD4` / `#FBBF24` | `17,31` / `12,20` / `6,55` / `12,24` / `10,85` | `≥ 4,5` | **Đạt (`0/5` trượt)** |

> **Cảnh báo grayscale (`palette_audit.py`):** trong 5 màu `--chart-1..5`, các màu `#C81E1E` (`L*=43,2`), `#0F766E` (`L*=44,5`), `#B45309` (`L*=46,9`) và `#64748B` (`L*=48,3`) có độ sáng gần nhau (`6` cặp dưới `ΔL* = 10` khi in đen trắng). Vì vậy **bắt buộc dùng mã hóa dư** trên mọi biểu đồ SVG:
> - `--chart-1` (`DyG-MF`): nét liền đậm `2,5px` + dấu `●` (circle) + nhãn cuối đường.
> - `--chart-2` (biến thể nhóm): nét chấm/liền `2,2px` + dấu `◆` (diamond) + nhãn cuối đường.
> - `--chart-3` (`w/o SEU` / Paper): nét đứt dài `5 4` + dấu `■` (square).
> - `--chart-4` (`MF thường` / baseline phụ): nét liền/đứt `2,2px` + dấu `○` (hollow circle).
> - `--chart-5` (tham chiếu / `w/o BR`): nét đứt mảnh `4 3` + dấu `▲` (triangle).

---

## 3. Typography, Spacing (lưới `4px`) & Elevation

### 3.1. Bộ font (xác minh hỗ trợ tiếng Việt trong `google-fonts.csv`)

```css
--font-serif: 'Crimson Pro', Georgia, 'Times New Roman', serif;       /* heading & KPI */
--font-sans:  'Be Vietnam Pro', 'Segoe UI', system-ui, sans-serif;    /* thân bài, UI, SVG */
--font-mono:  'JetBrains Mono', 'Cascadia Code', Consolas, monospace; /* badge, code, số trang */
```

- Nạp Google Fonts với `display=swap`; khi offline, tự fallback về `Georgia` / `Segoe UI` / `Consolas`.
- **Không dùng `Atkinson Hyperlegible`** cho deck tiếng Việt vì `google-fonts.csv` xác nhận font này chỉ có subset `latin | latin-ext`.

### 3.2. Thang Typography (`tabular-nums` bắt buộc cho số liệu)

| Vai trò | Font | Cỡ / Line-height / Weight | Ghi chú |
|---|---|---|---|
| `Display` (H1 Bìa) | Serif | `48–52px / 1,06 / 700` | Tracking `-0,02em` |
| `Title` (H2 Slide) | Serif | `28–30px / 1,12 / 700` | Cùng hàng với `Badge` số mục |
| `KPI Value` | Serif | `26–34px / 1,10 / 700` | `font-variant-numeric: tabular-nums` |
| `Lead` | Sans | `14,5px / 1,38 / 400–600` | Tối đa 1 dòng (~120 ký tự) |
| `Body / List` | Sans | `12,8–13,8px / 1,45 / 400` | Không giảm thân bài dưới `12px` |
| `Table Header / Cell` | Sans / Mono | `11,2–12,5px / 1,32` | Cột số căn phải, `tabular-nums` |
| `Badge / Meta / Code` | Mono | `10,5–11,5px / 600` | `r=32, β=20, μ=16%`, `08 / 22` |
| `Caption / Footer` | Sans / Mono | `11px / 1,32` | **Ngưỡng chữ nhỏ nhất toàn deck** |

### 3.3. Thang Spacing (lưới `4px`, density `nova`) & Elevation

```css
--space-1: 4px;   /* khoảng icon–chữ, padding badge nhỏ */
--space-2: 8px;   /* gap phần tử nội bộ, padding ô bảng gọn */
--space-3: 12px;  /* gap giữa khối con / padding card tight */
--space-4: 16px;  /* gap lưới chuẩn giữa các Card */
--space-5: 20px;  /* padding Card tiêu chuẩn */
--space-6: 24px;  /* khoảng cách section lớn */
--space-11: 44px; /* lề ngang an toàn của Master Slide */
```

- **Elevation tối giản (Swiss / `nova`):** ưu tiên `border: 1px solid var(--border)` thay vì bóng đậm; bóng duy nhất cho `Card` là `0 1px 2px rgba(15, 23, 42, 0.04)`. Riêng `.slide` trên viewport trình duyệt dùng bóng khung trình chiếu.
- **Spacing CSS:** dùng `display: flex|grid` kèm `gap`, **không dùng `space-x-*` / `space-y-*`** (quy tắc `shadcn/rules/styling.md`).

---

## 4. Danh mục Component Primitives (theo cấu trúc `shadcn/ui`)

Áp dụng mô hình **compound components** của `shadcn/ui` (dù viết bằng HTML/CSS thuần hay React):

| Component | Cấu trúc / Sub-parts | Biến thể & quy ước |
|---|---|---|
| **`Card`** | `CardHeader` (`CardTitle`, `CardDescription`) · `CardContent` · `CardFooter` | Nền `--card`, viền `1px solid var(--border)`, bo `--radius-lg`. Biến thể viền trên `3px` chỉ để phân loại (`--primary`, `--destructive`, `--group`) |
| **`Badge`** | Pill gọn, `white-space: nowrap`, `font-mono` | `default` (`--primary`), `secondary` (`--muted`), `outline` (viền `--input`), `group` (`--group-soft` + chữ `--group`), `dygmf` (`--dygmf-soft` + chữ `--destructive`) |
| **`Table`** | `TableHeader` · `TableBody` · `TableRow` · `TableHead` · `TableCell` | Bắt buộc dùng thẻ `<table>`, **không giả bảng bằng `div.grid`**. Style Booktabs: kẻ ngang trên/dưới `1,8px solid var(--input)`, không kẻ dọc thừa; tô `--dygmf-soft` cho hàng `DyG-MF`, `--group-soft` cho hàng biến thể nhóm |
| **`Alert`** | `AlertTitle` · `AlertDescription` (callouts giới hạn/cảnh báo) | `warning` (`--warning-soft`, viền trái `4px solid var(--warning)`). Không dùng `Alert` thay modal/dialog |
| **`Separator`** | Đường kẻ ngang/dọc `1px` màu `--border` | Thay thế `<hr>` và các `<div class="border-t">` tùy tiện |
| **`Progress`** | Thanh ngang `height: 3px`, bo `--radius-pill` | Nền `--border`, vạch chạy màu `--primary` (Paper) hoặc `--group` (Nhóm) |
| **`Button`** | Chip điều hướng bìa & nút HUD (`‹`, `›`, `⛶`) | `cursor: pointer`, chuyển trạng thái `150ms`, vòng focus `2px solid var(--ring)` |
| **`ChartContainer`** | Khung SVG (`--card`, viền `--border`) + `ChartLegend` | Luôn có `aria-label` mô tả biểu đồ, đơn vị trục rõ ràng, `viewBox` tỷ lệ cố định, đường lưới `--border` |

---

## 5. Master Slide (`1280 × 720 px`) & 7 Mẫu bố cục chuẩn

### 5.1. Khung Master 5 vùng cố định

1. **Top Accent Rail (`height: 4px`):** `--primary` (`#1E3A5F`) cho Paper (`1–7f`) & Kết luận (`09`); `--group` (`#0F766E`) cho Kiểm chứng nhóm (`8A–8E`).
2. **Header (`padding: 18px 44px 10px`, kẻ chân `Separator`):** trái = `Badge` số mục + `Title` Serif H2; phải = `Badge` ngữ cảnh (`PAPER · TABLE 2` hoặc `KIỂM CHỨNG NHÓM · BUOC8`).
3. **Lead bar (`padding: 10px 44px 0`):** 1 câu định hướng duy nhất, in đậm chủ thể chính.
4. **Content Grid (`.bd`, `flex: 1; min-height: 0; padding: 12px 44px 10px`):** dùng 1 trong 7 bố cục dưới đây, tuyệt đối không cuộn và không tràn khung.
5. **Footer (`height: 34px`, kẻ trên `Separator`, `padding: 0 44px`):** trái = để trống (`<span></span>` giữ cân bố cục); giữa = `Progress`; phải = số trang `01 / 22` (`font-mono`, `tabular-nums`).

### 5.2. Bảy mẫu bố cục chuẩn

1. **Cover Dark (`.slide-cover`):** nền `#0B1628`, lưới chấm SVG mờ, thanh ngang `#F87171` (`56px`), H1 Serif, mô tả phụ, nhóm `Button` chip nhảy mục (`data-go`), footer thông tin paper.
2. **Split Asymmetric (`1.18fr / 0.92fr` hoặc `0.96fr / 1.04fr`):** `Card` bảng/chẩn đoán + `ChartContainer`/ảnh PNG (`1`, `2`, `4`, `5`, `8A`, `8B`, `8D`).
3. **KPI Bento + 2 Columns:** hàng 3 `Card` KPI nhỏ (`grid-template-columns: repeat(3, 1fr)`) ở trên, phía dưới là bảng + 2 biểu đồ hoặc chẩn đoán + biểu đồ (hiện không slide nào dùng; slide `8E` cũ đã bỏ). Chỉ dùng hàng KPI khi số trong thẻ chưa có ở bảng/biểu đồ cùng slide.
4. **Dual Chart Comparison:** 1 `ChartLegend` chung ở trên, 2 `ChartContainer` SVG `1fr 1fr`, 1 dòng ghi chú đọc số ở dưới nếu cần (`7C`, `7D`, `7E`).
5. **3-Column Equal Cards:** 3 `Card` có dải viền trên `3px` phân vai màu sắc rõ ràng (`6B`, `7`, `09`).
6. **Full-Width Booktabs Table:** bảng dữ liệu trải toàn chiều rộng kèm thẻ thống kê gọn bên dưới (`5C`, `7F`).
7. **Full-Canvas Technical Diagram:** 1 `ChartContainer` SVG lớn cho Pipeline DyG-MF (`6`) hoặc sơ đồ so sánh 2 snapshot Output (`3`).

### 5.3. In & Xuất PDF
- `@media print`: `@page { size: 1280px 720px; margin: 0 }`; hiển thị lần lượt mọi `.slide` với `break-after: page`; ẩn HUD điều hướng `.ui`.

---

## 6. UX, Accessibility & Anti-Patterns (Checklist `ui-ux-pro-max` × `shadcn/ui`)

### Bắt buộc đạt
- **Độ tương phản:** chữ thường `≥ 4,5:1`, thành phần đồ họa/đường biểu đồ `≥ 3,0:1` trên mọi bề mặt (xem §2.4).
- **Focus & bàn phím:** mọi nút (`data-go`, `‹`, `›`, `⛶`) có `focus-visible` với `outline: 2px solid var(--ring); outline-offset: 2px` (không xóa focus ring), hỗ trợ phím `← → Space PageUp PageDown Home End F` và deep link `#n`.
- **Iconography:** dùng SVG mảnh (`lucide` style, `stroke-width: 1.75`) hoặc ký hiệu hình học SVG; **không dùng emoji làm icon UI**. Nút chỉ có icon phải có `aria-label` và `title`.
- **Motion:** chuyển động tinh gọn `150–250ms` (không animate `width`/`height` lớn); tôn trọng `@media (prefers-reduced-motion: reduce)`.
- **Không che nội dung:** cụm nút HUD `.ui` chỉ hiện khi hover và đặt phía trên đường Footer để không che số trang `01 / 22`.

### Anti-patterns cần tránh
- Footer có chữ nhãn deck/phần/phiên bản (ví dụ `DyG-MF · Kiểm chứng nhóm · buoc7`): footer chỉ gồm `Progress` và số trang.
- Dòng hoặc dải ghi nguồn trên slide nội dung (tên tệp CSV, thư mục `results/`, mã phiên bản `buoc*`, mã findings, "Nguồn: Table/Fig. …"). Nguồn ghi ở `SLIDE_OUTLINE.md` và `docs/findings.md`; slide bìa giữ trích dẫn paper. Ghi chú cần để đọc đúng số (ký hiệu `*`/`†`, giá trị xấp xỉ, đường không vẽ, độ lệch chuẩn) vẫn được giữ, không kèm tên tệp.
- Hàng thẻ KPI lặp lại số đã có trong bảng hoặc biểu đồ trên cùng slide.
- Dùng `div.grid` để giả bảng dữ liệu thay vì `<table>`.
- Viết mã màu hex thô hoặc class màu cố định (`text-red-600`, `bg-blue-500`) thay vì semantic token.
- Gắn màu `--destructive` cho nút trang trí không liên quan đến `DyG-MF`.
- Phân biệt chuỗi biểu đồ **chỉ bằng màu sắc** mà thiếu kiểu nét/marker/nhãn cuối đường.
- Chữ thân bài nhỏ hơn `12px`, chú thích/footer nhỏ hơn `11px`, hoặc tràn khung dọc/ngang tại `1280 × 720 px`.
- Dùng font thiếu subset `vietnamese` gây lệch dấu hoặc vỡ weight.

---

## 7. Quy tắc học thuật & Trung thực dữ liệu (DyG-MF)

- **Tệp xuất bản duy nhất:** [presentation/DyG-MF.html](file:///C:/Users/Admin/Documents/Projects/DyG-MF/presentation/DyG-MF.html) — sửa trực tiếp tại chỗ, tự chứa hoàn toàn (4 ảnh PNG từ paper nhúng base64, biểu đồ inline SVG), không tạo các bản sao `v10.html`.
- **Ngôn ngữ:** tiếng Việt có dấu, giọng trung tính học thuật; giữ nguyên thuật ngữ ML/graph (*embedding, snapshot, landmark, modularity, recall, readout, scalability, robustness*); giải nghĩa từ viết tắt ở lần xuất hiện đầu.
- **Không phóng đại:** tránh từ tuyệt đối hóa (*duy nhất, tất yếu, vượt trội, sống còn, chứng minh hoàn toàn*). Luôn ghi rõ cỡ mẫu, tập seed, cấu hình (`r`, `β`, `μ`) và giới hạn đối chiếu (không so 1-1 mẫu Birth-Death 2.394 nút hay Dublin Top 5 ngày 272–410 nút với bản 30K/11K của paper).
- **Attribution & giới hạn khoa học:**
  - Bộ sinh `bench_birthdeath` thuộc về **Derek Greene et al. (ASONAM 2010, `gen-dynamic-20161220`)**, không phải tác giả DyG-MF.
  - Mọi biến thể cải tiến của nhóm (`PPMI, bỏ t+1`, `SEU so với t-1`, `init="compact"`) luôn gắn nhãn `(nhóm)`.
  - Không trộn hai tập seed khác nhau vào cùng một biểu đồ so sánh.
  - Không lấy H12 làm bằng chứng cho số hạng BR (`β·Tr(FᵀLF)`); không khẳng định BR vô ích nói chung khi chưa thử trên Birth-Death 30K hoặc Dublin 11K gốc.
- **Kiểm tra trước khi bàn giao:** xác nhận SHA-256 4/4 ảnh base64 nguyên vẹn, mọi `data-go` hợp lệ, kiểm tra trực quan ở `1280 × 720 px` bằng trình duyệt headless để bảo đảm zero overflow và tương phản rõ ràng.
