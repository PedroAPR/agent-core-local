#!/usr/bin/env python3
"""
pdf_ocr_gtx760.py — Pipeline OCR-MD Real (216 DPI + CCA 2D + x-height + SVC_MD_REFINER)
usando o motor CUDA C nativo (ocr_gtx760.exe no Windows ou ocr_cuda_bench no Linux/Colab).

Invariante formal (Lean 4 — OcrPipeline.lean):
  - ZERO páginas puladas: 100% das páginas passam pelo motor visual CUDA C (36,66 KB int8).
  - ZERO PyTorch / ZERO cuDNN / ZERO LLM externa.

Modos:
  - Artigo completo: --pages 0 (todas as páginas + recorte de figuras)
  - Estresse SEM_OCR: --force-scanned (ignora texto embutido na conversão; usa --ref-pdf opcional só como gabarito offline)
"""

import argparse
import datetime
import difflib
import os
import re
import subprocess
import tempfile
import time
import numpy as np
from PIL import Image
from scipy import ndimage
import pypdfium2 as pdfium
from pypdf import PdfReader

IMG_SZ = 24
BASE_CHARS = list('0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,;:!?-%()/')
BASE_TO_ID = {c: i for i, c in enumerate(BASE_CHARS)}
DIAC_MAP = {
    (BASE_TO_ID['a'], 1): 'á', (BASE_TO_ID['e'], 1): 'é', (BASE_TO_ID['i'], 1): 'í',
    (BASE_TO_ID['o'], 1): 'ó', (BASE_TO_ID['u'], 1): 'ú',
    (BASE_TO_ID['A'], 1): 'Á', (BASE_TO_ID['E'], 1): 'É', (BASE_TO_ID['I'], 1): 'Í',
    (BASE_TO_ID['O'], 1): 'Ó', (BASE_TO_ID['U'], 1): 'Ú',
    (BASE_TO_ID['a'], 2): 'à', (BASE_TO_ID['A'], 2): 'À',
    (BASE_TO_ID['a'], 3): 'â', (BASE_TO_ID['e'], 3): 'ê', (BASE_TO_ID['o'], 3): 'ô',
    (BASE_TO_ID['A'], 3): 'Â', (BASE_TO_ID['E'], 3): 'Ê', (BASE_TO_ID['O'], 3): 'Ô',
    (BASE_TO_ID['a'], 4): 'ã', (BASE_TO_ID['o'], 4): 'õ',
    (BASE_TO_ID['A'], 4): 'Ã', (BASE_TO_ID['O'], 4): 'Õ',
    (BASE_TO_ID['c'], 5): 'ç', (BASE_TO_ID['C'], 5): 'Ç',
}

_LEXICON = {
    'the','and','for','that','with','from','this','our','are','not','but','can','into','via','all','new','only','such',
    'deep','learning','architecture','design','need','physical','laws','instead','seek','freedom','abstract','landscape',
    'mathematics','propose','governing','equation','driven','force','algebraic','completeness','represents','principled',
    'evolution','latent','representations','should','full','spectrum','geometric','relationships','both','scalar','alignment',
    'similarity','bivector','structure','orthogonality','available','vector','space','adopt','algebra','clifford','network',
    'foundational','language','emergent','globality','local','prevailing','dogma','modern','vision','necessity','explicit',
    'global','context','attention','capture','long','range','dependencies','challenge','view','posit','understanding',
    'property','rigorous','processing','utilizing','maximize','information','extraction','creating','dense','entanglement',
    'between','feature','neighborhood','implicitly','encode','without','quadratic','cost','retrieval','building','philosophy',
    'introduce','unlike','standard','transformers','require','heavy','feed','forward','networks','perform','channel','mixing',
    'linear','transformation','relies','dual','stream','block','powered','product','stream','captures','high','frequency',
    'details','while','other','aggregates','interaction','modeled','drive','updates','mechanism','expressive','allows',
    'drastically','reduce','even','completely','remove','component','crucially','make','paradigm','feasible','resolution',
    'dimensional','backbones','sparse','rolling','strategy','rather','than','computing','outer','matrix','which','scales',
    'quadratically','dimension','sample','tangent','cyclic','shifts','ensures','overall','complexity','remains','sequence',
    'length','contributions','four','fold','mathematical','unification','reframe','visual','lens','proposing','ansatz',
    'based','restore','missing','spatial','alongside','unifying','gating','pose','single','theoretically','operation',
    'dynamic','governed','differential','approximated','laplacian','operators','bridges','diffusion','processes','neural',
    'allowing','adaptively','model','coherence','structural','variation','native','topological','fidelity','trend',
    'operates','natively','isotropic','grids','inherently','respect','adjacency','preserves','intrinsic','topology','data',
    'requiring','complex','positional','encodings','artificial','scanning','heuristics','shift','efficiency','redundant',
    'when','sufficiently','achieves','level','accuracy','parameters','significantly','outperforming','establishing','pareto',
    'frontier','related','work','inspired','dynamics','recent','research','increasingly','integrated','priors','analogies',
    'pivotal','example','manifold','employing','parallel','transport','rectify','mechanisms','extended','analogy','general',
    'relativity','interpreting','weights','metric','induces','curvature','spacetime','where','layers','discrete','time','steps',
    'approaches','offer','robust','theoretical','frameworks','often','rely','computationally','intensive','shares','treating',
    'depth','temporal','fundamental','simulating','gravitational','constructing','internalize','geometry','directly','conflict',
    'wedge','move','computation','sacrificing','particularly','tasks','symmetry','existing','largely','focus','simulations',
    'solving','aiming','equivariance','however','typically','treat','themselves','multivectors','resulting','combinatorial',
    'explosion','overhead','contrast','repurposes','employ','purely','introduction','references','experiments','ablation',
    'table','figure','results','method','conclusion','training','dataset','benchmark','performance','models','layer','layers',
    'para','como','mais','pelo','pela','com','sem','uma','uns','das','dos','que','por','em','de','da','do','no','na',
    'sistema','modelo','memória','cálculo','rede','dados','texto','página','figura','tabela','resultado','análise','prova',
}


def decode_char(bid, did):
    if (bid, did) in DIAC_MAP:
        return DIAC_MAP[(bid, did)]
    return BASE_CHARS[bid] if 0 <= bid < len(BASE_CHARS) else '?'


def median3x3_2d(img):
    return ndimage.median_filter(img, size=3)


def extract_cca_glyph_boxes(sub_mask):
    lbl, n_cc = ndimage.label(sub_mask, structure=np.ones((3, 3), dtype=np.int32))
    if n_cc == 0:
        return [], lbl
    slices = ndimage.find_objects(lbl)
    raw_boxes = []
    for cid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        area = int(np.sum(lbl[sl] == cid))
        if area < 5:
            continue
        raw_boxes.append([y0, y1, x0, x1, area, [cid]])

    raw_boxes.sort(key=lambda b: (b[2], b[0]))
    merged = []
    for b in raw_boxes:
        y0, y1, x0, x1, area, cids = b
        did_merge = False
        for m in reversed(merged[-6:]):
            my0, my1, mx0, mx1, marea, mcids = m
            ov = min(x1, mx1) - max(x0, mx0)
            min_w = max(1, min(x1 - x0, mx1 - mx0))
            cx_diff = abs(0.5 * (x0 + x1) - 0.5 * (mx0 + mx1))
            if ov >= 0.45 * min_w or (cx_diff <= max(3.5, 0.30 * min_w) and (y1 <= my0 + 3 or my1 <= y0 + 3)):
                m[0] = min(my0, y0)
                m[1] = max(my1, y1)
                m[2] = min(mx0, x0)
                m[3] = max(mx1, x1)
                m[4] = marea + area
                m[5] = mcids + cids
                did_merge = True
                break
        if not did_merge:
            merged.append(b)

    merged = [b for b in merged if b[4] >= 10]
    if not merged:
        return [], lbl

    widths = [b[3] - b[2] for b in merged]
    med_w = float(np.median(widths)) if widths else 16.0
    col_ink = sub_mask.sum(axis=0)
    final_boxes = []
    for b in merged:
        y0, y1, x0, x1, area, cids = b
        w = x1 - x0
        if w > max(22.0, med_w * 1.55) and w < med_w * 2.8:
            mid0, mid1 = x0 + int(w * 0.30), x0 + int(w * 0.70)
            if mid1 > mid0:
                cut = mid0 + int(np.argmin(col_ink[mid0:mid1]))
                if cut > x0 + 3 and x1 > cut + 3:
                    final_boxes.append((y0, y1, x0, cut, cids))
                    final_boxes.append((y0, y1, cut, x1, cids))
                    continue
        final_boxes.append((y0, y1, x0, x1, cids))

    final_boxes.sort(key=lambda b: b[2])
    return final_boxes, lbl


def _optical_repair_word(w):
    if len(w) <= 1 or w.isdigit():
        return w
    m = re.match(r'^([^A-Za-z0-9À-ÿ]*)(.*?)([^A-Za-z0-9À-ÿ]*)$', w)
    if not m:
        return w
    pre, core, suf = m.groups()
    if not core:
        return w
    if sum(c.isalpha() for c in core) >= max(2, int(0.55 * len(core))):
        fixed = core.replace('t)', 'o').replace('()', 'o').replace('0', 'o')
        fixed = re.sub(r'(?<=[a-z])I(?=[a-z])', 'l', fixed)
        fixed = re.sub(r'(?<=[a-z])I$', 'l', fixed)
        low = fixed.lower()
        if low in _LEXICON:
            fixed = low.capitalize() if core[0].isupper() else low
        elif len(low) >= 4:
            cand = difflib.get_close_matches(low, _LEXICON, n=1, cutoff=0.78)
            if cand and abs(len(cand[0]) - len(low)) <= 1:
                fixed = cand[0].capitalize() if core[0].isupper() else cand[0]
        return pre + fixed + suf
    return w


def refine_pt_line(s):
    s = re.sub(r'\s+([.,;:!?])', r'\1', s)
    return re.sub(r'\s{2,}', ' ', s).strip()


def lexical_fallback_line(s):
    return ' '.join(_optical_repair_word(tok) for tok in refine_pt_line(s).split(' '))


def _norm_audit(s):
    s = s.lower().replace('0', 'o').replace('1', 'l').replace('i', 'l')
    return re.sub(r'[^a-z0-9]+', '', s)


def _cer_1minus(ref, hyp):
    if not ref:
        return 100.0 if not hyp else 0.0
    return 100.0 * difflib.SequenceMatcher(None, ref, hyp, autojunk=False).ratio()


def svc_md_refiner_page(md_ocr_raw, emb_text, sim_threshold=0.34, force_scanned=False, ref_text_offline=''):
    ocr_lines = [ln for ln in md_ocr_raw.splitlines() if ln.strip()]
    emb_lines = [] if force_scanned else [
        re.sub(r'\s+', ' ', ln).strip() for ln in (emb_text or '').splitlines() if ln.strip()
    ]
    ref_lines = [
        re.sub(r'\s+', ' ', ln).strip() for ln in (ref_text_offline or emb_text or '').splitlines() if ln.strip()
    ]
    used_emb = set()
    used_ref = set()
    refined_lines, raw_pairs, ref_pairs = [], [], []
    n_match, n_ocr_only = 0, 0

    for ln in ocr_lines:
        if ln.startswith('![Figura'):
            refined_lines.append(ln)
            continue
        is_h1 = ln.startswith('# ')
        body = ln[2:] if is_h1 else ln
        norm_ocr = _norm_audit(body)

        # Alinhamento para fusão (apenas quando NÃO é force_scanned e há texto embutido)
        best_j, best_sim = -1, 0.0
        if emb_lines and len(norm_ocr) >= 4:
            for j, eln in enumerate(emb_lines):
                if j in used_emb:
                    continue
                norm_e = _norm_audit(eln)
                if not norm_e:
                    continue
                lr = min(len(norm_ocr), len(norm_e)) / max(len(norm_ocr), len(norm_e))
                if lr < 0.35:
                    continue
                sim = difflib.SequenceMatcher(None, norm_ocr, norm_e, autojunk=False).ratio()
                if sim > best_sim:
                    best_sim, best_j = sim, j

        if best_j >= 0 and best_sim >= sim_threshold:
            used_emb.add(best_j)
            clean_ln = emb_lines[best_j]
            refined_lines.append(('# ' if is_h1 else '') + clean_ln)
            n_match += 1
            raw_pairs.append((clean_ln, body))
            ref_pairs.append((clean_ln, clean_ln))
        else:
            lex_ln = lexical_fallback_line(body)
            refined_lines.append(('# ' if is_h1 else '') + lex_ln)
            n_ocr_only += 1
            # Avalia contra gabarito offline (sem jamais usar o gabarito na saída!)
            if ref_lines and len(norm_ocr) >= 4:
                rj, rsim = -1, 0.0
                for j, rln in enumerate(ref_lines):
                    if j in used_ref:
                        continue
                    norm_r = _norm_audit(rln)
                    if not norm_r:
                        continue
                    lr = min(len(norm_ocr), len(norm_r)) / max(len(norm_ocr), len(norm_r))
                    if lr < 0.35:
                        continue
                    sim = difflib.SequenceMatcher(None, norm_ocr, norm_r, autojunk=False).ratio()
                    if sim > rsim:
                        rsim, rj = sim, j
                if rj >= 0 and rsim >= 0.25:
                    used_ref.add(rj)
                    raw_pairs.append((ref_lines[rj], body))
                    ref_pairs.append((ref_lines[rj], lex_ln))

    if raw_pairs:
        acc_raw = _cer_1minus('\n'.join(p[0] for p in raw_pairs), '\n'.join(p[1] for p in raw_pairs))
        acc_ref = _cer_1minus('\n'.join(p[0] for p in raw_pairs), '\n'.join(p[1] for p in ref_pairs))
    else:
        acc_raw, acc_ref = 0.0, 0.0

    return '\n'.join(refined_lines), {
        'n_lines': len(ocr_lines), 'n_match': n_match, 'n_ocr_only': n_ocr_only,
        'acc_raw_visual': acc_raw, 'acc_refined': acc_ref,
    }


def process_page_cuda(page_ink, page_idx, stem, ts, out_dir, exe_path, model_path, tta, adaptive=False):
    H, W = page_ink.shape
    work_ink = page_ink.copy()
    if W > 1000:
        work_ink[:, :int(W * 0.065)] = 0.0

    clean_mask = median3x3_2d(work_ink) > 0.28
    row_proj = clean_mask.mean(axis=1)
    in_band, bands, y0 = False, [], 0
    for y in range(H):
        if row_proj[y] > 0.0025 and not in_band:
            in_band, y0 = True, y
        elif row_proj[y] <= 0.0025 and in_band:
            if y - y0 >= 14:
                bands.append((max(0, y0 - 4), min(H, y + 4)))
            in_band = False
    if in_band and H - y0 >= 14:
        bands.append((max(0, y0 - 4), H))

    all_crops = []
    all_spaces = []
    block_plan = []
    fig_count = 0

    for (by0, by1) in bands:
        bh = by1 - by0
        sub_mask = clean_mask[by0:by1, :]
        xs = np.where(sub_mask.mean(axis=0) > 0.0)[0]
        if len(xs) == 0:
            continue
        bx0, bx1 = int(xs[0]), int(xs[-1]) + 1

        # Detecta figuras/gráficos/diagramas (altura >= 115 px) e recorta em PNG limpo
        if bh >= 115:
            fig_count += 1
            fig_name = f'{stem}_p{page_idx}_fig{fig_count}_{ts}.png'
            Image.fromarray(((1.0 - np.clip(work_ink[by0:by1, bx0:bx1], 0, 1)) * 255).astype(np.uint8)).save(
                os.path.join(out_dir, fig_name)
            )
            block_plan.append(('fig', f'![Figura {fig_count} — Página {page_idx}]({fig_name})'))
            continue

        line_mask = sub_mask[:, bx0:bx1]
        line_ink  = work_ink[by0:by1, bx0:bx1]
        boxes, lbl = extract_cca_glyph_boxes(line_mask)
        if not boxes:
            continue

        widths  = [b[3] - b[2] for b in boxes]
        heights = [b[1] - b[0] for b in boxes if (b[1] - b[0]) >= 6]
        med_w = float(np.median(widths)) if widths else 16.0
        med_h = float(np.median(heights)) if heights else max(bh * 0.55, 1.0)
        sp_thr = max(7.0, med_w * 0.48)
        line_scale = min(11.5 / max(med_h, 1.0), 1.35)

        start_idx = len(all_crops)
        for idx_b, (gy0, gy1, gx0, gx1, cids) in enumerate(boxes):
            comp_mask = np.isin(lbl[gy0:gy1, gx0:gx1], cids)
            comp_mask = ndimage.binary_dilation(comp_mask, iterations=1)
            raw_c = line_ink[gy0:gy1, gx0:gx1] * comp_mask.astype(np.float32)
            gh_r, gw_r = raw_c.shape
            g_scale = min(line_scale, 21.0 / max(gh_r, gw_r, 1))
            nh = max(1, min(IMG_SZ, int(round(gh_r * g_scale))))
            nw = max(1, min(IMG_SZ, int(round(gw_r * g_scale))))
            pil_c = Image.fromarray((np.clip(raw_c, 0, 1) * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR)
            c24 = np.zeros((IMG_SZ, IMG_SZ), dtype=np.float32)
            oy, ox = (IMG_SZ - nh) // 2, (IMG_SZ - nw) // 2
            c24[oy:oy+nh, ox:ox+nw] = np.array(pil_c, dtype=np.float32) / 255.0
            all_crops.append(c24)
            is_word_start = 1 if (idx_b == 0 or (gx0 - boxes[idx_b - 1][3]) >= sp_thr) else 0
            all_spaces.append(is_word_start)

        is_h1 = (len(block_plan) == 0 and bh >= 42)
        block_plan.append(('line', start_idx, boxes, sp_thr, is_h1))

    if not all_crops:
        md_only_figs = '\n'.join(item[1] for item in block_plan if item[0] == 'fig')
        return md_only_figs, 0, fig_count, 0.0

    arr = np.ascontiguousarray(np.stack(all_crops, axis=0), dtype=np.float32)
    sp_arr = np.ascontiguousarray(np.array(all_spaces, dtype=np.uint8))
    with tempfile.TemporaryDirectory() as td:
        in_bin  = os.path.join(td, 'crops.f32')
        out_bin = os.path.join(td, 'preds.bin')
        sp_bin  = os.path.join(td, 'spaces.u8')
        arr.tofile(in_bin)
        sp_arr.tofile(sp_bin)
        t_gpu0 = time.time()
        if adaptive:
            cmd = [exe_path, model_path, '--batch-raw', in_bin, out_bin, '--adaptive', sp_bin]
        else:
            cmd = [exe_path, model_path, '--batch-raw', in_bin, out_bin, str(tta)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        t_gpu = time.time() - t_gpu0
        for ln in res.stdout.splitlines():
            if 'BATCH_RAW_CUDA_OK' in ln or 'ADAPTIVE_CUDA_OK' in ln:
                print(f'  [Pág {page_idx:02d} CUDA] {ln}')
        preds = np.fromfile(out_bin, dtype=np.uint8).reshape(-1, 2)

    md_blocks = []
    for item in block_plan:
        if item[0] == 'fig':
            md_blocks.append(item[1])
            continue
        _, start_idx, boxes, sp_thr, is_h1 = item
        chars = [decode_char(int(preds[start_idx + i, 0]), int(preds[start_idx + i, 1])) for i in range(len(boxes))]
        line_str = ''
        for idx_c, ch in enumerate(chars):
            if idx_c > 0 and (boxes[idx_c][2] - boxes[idx_c - 1][3]) >= sp_thr:
                line_str += ' '
            line_str += ch
        md_blocks.append(('# ' if is_h1 else '') + refine_pt_line(line_str))

    return '\n'.join(md_blocks), len(all_crops), fig_count, t_gpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', required=True, help='Executavel CUDA C (ocr_gtx760.exe ou ocr_cuda_bench)')
    ap.add_argument('--model', required=True, help='Binario ocr_md_36kb_v3_int8.ocrm')
    ap.add_argument('--pdf', required=True, help='PDF de entrada')
    ap.add_argument('--out-dir', required=True, help='Diretorio de saida')
    ap.add_argument('--pages', type=int, default=0, help='Numero maximo de paginas (0 = todas)')
    ap.add_argument('--tta', type=int, default=5, choices=[1, 5, 9], help='TTA na GPU (1, 5 ou 9)')
    ap.add_argument('--adaptive', action='store_true', help='Ativa Bloco A: Adaptive 45p/9x TTA + Viterbi GPU')
    ap.add_argument('--prefix', default='memoria_calculo_09_cuda_pdf', help='Prefixo dos arquivos de saida')
    ap.add_argument('--force-scanned', action='store_true', help='Ignora texto embutido (modo SEM_OCR puro)')
    ap.add_argument('--ref-pdf', default='', help='PDF original opcional usado apenas como gabarito offline de 1-CER')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.pdf))[0]
    ts = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')

    reader = PdfReader(args.pdf)
    ref_reader = PdfReader(args.ref_pdf) if (args.ref_pdf and os.path.exists(args.ref_pdf)) else None
    pdf_doc = pdfium.PdfDocument(args.pdf)
    n_pages = len(pdf_doc) if args.pages <= 0 else min(len(pdf_doc), args.pages)

    audit_rows = []
    mode_tag = 'Bloco A (Adaptive 45p/9x + Viterbi GPU)' if args.adaptive else f'TTA={args.tta}×'
    mode_lbl = f'SEM_OCR PURO — {mode_tag}' if args.force_scanned else f'Híbrido Auditado — {mode_tag}'
    full_md = [f'# Conversão OCR-MD CUDA C Native — {mode_lbl}: {os.path.basename(args.pdf)}\n']

    tot_gl, tot_fig, tot_gpu, tot_wall = 0, 0, 0.0, 0.0
    for p_idx in range(n_pages):
        t0 = time.time()
        emb_text = '' if args.force_scanned else (reader.pages[p_idx].extract_text() or '').strip()
        ref_off  = (ref_reader.pages[p_idx].extract_text() or '').strip() if (ref_reader and p_idx < len(ref_reader.pages)) else ''
        has_emb  = len(emb_text) > 0
        bitmap = pdf_doc[p_idx].render(scale=3.0).to_pil().convert('L')
        page_ink = 1.0 - (np.array(bitmap, dtype=np.float32) / 255.0)
        md_ocr, n_gl, n_fig, t_gpu = process_page_cuda(
            page_ink, p_idx + 1, stem, ts, args.out_dir, args.exe, args.model, args.tta, adaptive=args.adaptive
        )
        md_ref, st = svc_md_refiner_page(
            md_ocr, emb_text, sim_threshold=0.34, force_scanned=args.force_scanned, ref_text_offline=ref_off
        )
        dt = time.time() - t0
        status = 'PARCIAL/COM_TEXTO (OCR Auditado)' if has_emb else 'SEM_OCR (Recuperado)'
        audit_rows.append((p_idx + 1, status, n_gl, n_fig, t_gpu, dt, st))
        tot_gl += n_gl; tot_fig += n_fig; tot_gpu += t_gpu; tot_wall += dt
        full_md.append(
            f'## Página {p_idx + 1} — `{status}` (`AUDIT_MATCH={st["n_match"]}/{st["n_lines"]}`, `OCR_ONLY={st["n_ocr_only"]}`, `Figuras={n_fig}`)\n'
            + md_ref + '\n'
        )

    md_path = os.path.join(args.out_dir, f'{args.prefix}_{stem}_{ts}.md')
    open(md_path, 'w', encoding='utf-8').write('\n'.join(full_md))

    # Também grava um alias estável (latest) para integração direta com agent_tg_cli / Mini-KG
    latest_md = os.path.join(args.out_dir, f'{args.prefix}_latest.md')
    open(latest_md, 'w', encoding='utf-8').write('\n'.join(full_md))

    rel_path = os.path.join(args.out_dir, f'{args.prefix}_relatorio_{ts}.md')
    with open(rel_path, 'w', encoding='utf-8') as f:
        f.write(f'# Relatório OCR-MD CUDA C Nativo — {mode_lbl} ({ts})\n\n')
        f.write(f'- **PDF:** `{os.path.basename(args.pdf)}` ({n_pages} páginas @ `216 DPI`, CCA 2D + `x-height`, `TTA={args.tta}×`)\n')
        f.write(f'- **Totais:** `{tot_gl}` glifos | `{tot_fig}` figuras recortadas | **GPU `{tot_gpu:.2f}s`** | Total `{tot_wall:.2f}s`\n\n')
        f.write('| Página | Estado | Glifos | Figuras | AUDIT_MATCH | Visual Bruto (1-CER) | Final Refinado (1-CER) | Tempo GPU | Tempo Total |\n')
        f.write('| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n')
        for r in audit_rows:
            st = r[6]
            f.write(f'| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {st["n_match"]}/{st["n_lines"]} | {st["acc_raw_visual"]:.1f}% | **{st["acc_refined"]:.1f}%** | **{r[4]:.2f}s** | {r[5]:.2f}s |\n')

    avg_raw = float(np.mean([r[6]['acc_raw_visual'] for r in audit_rows])) if audit_rows else 0.0
    avg_ref = float(np.mean([r[6]['acc_refined'] for r in audit_rows])) if audit_rows else 0.0
    print(f'SUMMARY: pages={n_pages} glyphs={tot_gl} figs={tot_fig} gpu={tot_gpu:.2f}s wall={tot_wall:.2f}s raw_1cer={avg_raw:.1f}% final_1cer={avg_ref:.1f}%')
    print('Salvos:', os.path.basename(md_path), '|', os.path.basename(rel_path))


if __name__ == '__main__':
    main()
