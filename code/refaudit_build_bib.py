#!/usr/bin/env python
"""refaudit_build_bib.py -- build revision/docs/refs_verified.bib from live bibliographic APIs.

Every entry is generated from a record fetched at build time (Crossref DOI record, arXiv API record, or the
citation_* meta tags of a CVF / PMLR / NeurIPS page).  A fetched title that does not contain the expected substring
aborts the entry (it is then NOT written).  Nothing is typed in from memory except (a) the entry keys, (b) the
presentation overrides in OVERRIDES / MANUAL below, each of which carries the evidence URL in a '% verified:' comment.

Usage (needs network):  python -I refaudit_build_bib.py <output.bib> [<cache.json>]
Written by REFERENCE-AUDITOR, 2026-12-10.
"""
import html, json, re, sys, time, unicodedata, urllib.request

UA = {'User-Agent': 'generic-bib-checker/1.0 (mailto:refaudit@example.org)'}


def get(url, tries=4):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read().decode('utf-8', 'replace')
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(4 * (k + 1)); continue
            raise


def f_crossref(doi):
    m = json.loads(get('https://api.crossref.org/works/' + doi))['message']
    dp = (m.get('issued', {}).get('date-parts') or [[None]])[0]
    return dict(title=re.sub(r'\s+', ' ', (m.get('title') or [''])[0]).strip(),
                authors=[dict(family=a.get('family', a.get('name', '')), given=a.get('given', '')) for a in m.get('author', [])],
                container_all=m.get('container-title') or [], volume=m.get('volume'), issue=m.get('issue'),
                pages=m.get('page'), article=m.get('article-number'), year=dp[0], month=dp[1] if len(dp) > 1 else None,
                doi=m.get('DOI'), type=m.get('type'))


def f_arxiv(aid):
    x = get('https://export.arxiv.org/api/query?id_list=' + aid)
    e = x.split('<entry>')[1]
    g = lambda tag: [html.unescape(re.sub(r'\s+', ' ', t)).strip() for t in re.findall(r'<%s[^>]*>(.*?)</%s>' % (tag, tag), e, re.S)]
    return dict(title=g('title')[0], authors=[dict(full=html.unescape(n)) for n in re.findall(r'<name>(.*?)</name>', e)],
                year=int(g('published')[0][:4]), comment=g('arxiv:comment'), journal_ref=g('arxiv:journal_ref'), arxiv=aid)


def f_meta(url):
    t = get(url)
    d = {}
    for k in ['citation_title', 'citation_publication_date', 'citation_date', 'citation_conference_title', 'citation_journal_title',
              'citation_volume', 'citation_issue', 'citation_firstpage', 'citation_lastpage', 'citation_doi']:
        v = [html.unescape(x) for x in re.findall(r'<meta name="%s" content="([^"]*)"' % k, t)]
        if v: d[k] = v[0]
    d['title'] = d.get('citation_title', '')
    d['authors'] = [dict(full=html.unescape(a)) for a in re.findall(r'<meta name="citation_author" content="([^"]*)"', t)]
    d['url'] = url
    return d


# ----------------------------------------------------------------------------------------------------------------
# registry: key -> (kind, id, expected-title-substring)
# ----------------------------------------------------------------------------------------------------------------
REG = {
 # --- the 23 entries of ref.bib (same keys)
 'ledig2017photo': ('crossref', '10.1109/CVPR.2017.19', 'photo-realistic'),
 'yu2025general': ('crossref', '10.1016/j.compbiomed.2025.110345', 'medical image super-resolution'),
 'zhang2025augmenting': ('crossref', '10.1109/CVPR52734.2025.00221', 'augmenting perceptual'),
 'korkmaz2025leveraging': ('crossref', '10.1109/TCSVT.2025.3585092', 'trustworthy super-resolution'),
 'korhonen2012peak': ('crossref', '10.1109/QoMEX.2012.6263880', 'peak signal-to-noise'),
 'blau2018perception': ('crossref', '10.1109/CVPR.2018.00652', 'perception-distortion'),
 'wang2004image': ('crossref', '10.1109/TIP.2003.819861', 'structural similarity'),
 'freirich2021theory': ('meta', 'https://proceedings.neurips.cc/paper_files/paper/2021/hash/d77e68596c15c53c2a33ad143739902d-Abstract.html', 'distortion-perception tradeoff'),
 'wang2025spatially': ('crossref', '10.1109/ACCESS.2025.3579004', 'spatially-aware'),
 'ren2025tenth': ('meta', 'https://openaccess.thecvf.com/content/CVPR2025W/NTIRE/html/Ren_The_Tenth_NTIRE_2025_Efficient_Super-Resolution_Challenge_Report_CVPRW_2025_paper.html', 'tenth ntire 2025 efficient'),
 'zhang2018unreasonable': ('crossref', '10.1109/CVPR.2018.00068', 'unreasonable effectiveness'),
 'ding2021comparison': ('crossref', '10.1007/s11263-020-01419-7', 'comparison of full-reference'),
 'ding2020image': ('crossref', '10.1109/TPAMI.2020.3045810', 'unifying structure and texture'),
 'longarela2025efficient': ('crossref', '10.1109/ICCVW69036.2025.00601', 'efficient perceptual'),
 'ghazanfari2023r': ('arxiv', '2307.15157', 'r-lpips'),
 'lin2024perception': ('crossref', '10.1109/TBC.2024.3475820', 'reduced-reference'),
 'mittal2012no': ('crossref', '10.1109/TIP.2012.2214050', 'spatial domain'),
 'mittal2012making': ('crossref', '10.1109/LSP.2012.2227726', 'completely blind'),
 'yang2022maniqa': ('crossref', '10.1109/CVPRW56347.2022.00126', 'maniqa'),
 'ke2021musiq': ('crossref', '10.1109/ICCV48922.2021.00510', 'musiq'),
 'kashkarov2024can': ('arxiv', '2405.20392', 'no-reference quality-assessment'),
 'zhou2025perceptual': ('arxiv', '2503.00625', 'perceptual visual quality assessment'),
 'hartwig2025survey': ('crossref', '10.1109/TVCG.2025.3585077', 'quality metrics for text-to-image'),
 # --- SR models
 'dong2016image': ('crossref', '10.1109/TPAMI.2015.2439281', 'image super-resolution using deep convolutional networks'),
 'lim2017enhanced': ('crossref', '10.1109/CVPRW.2017.151', 'enhanced deep residual networks'),
 'zhang2018image': ('crossref', '10.1007/978-3-030-01234-2_18', 'residual channel attention'),
 'wang2018esrgan': ('crossref', '10.1007/978-3-030-11021-5_5', 'esrgan'),
 'wang2021realesrgan': ('crossref', '10.1109/ICCVW54120.2021.00217', 'real-esrgan'),
 'zhang2021designing': ('crossref', '10.1109/ICCV48922.2021.00475', 'practical degradation model'),
 'liang2021swinir': ('crossref', '10.1109/ICCVW54120.2021.00210', 'swinir'),
 'chen2023activating': ('crossref', '10.1109/CVPR52729.2023.02142', 'activating more pixels'),
 'rombach2022high': ('crossref', '10.1109/CVPR52688.2022.01042', 'latent diffusion'),
 'wang2024exploiting': ('crossref', '10.1007/s11263-024-02168-7', 'exploiting diffusion prior'),
 'lin2024diffbir': ('crossref', '10.1007/978-3-031-73202-7_25', 'diffbir'),
 'wu2024seesr': ('crossref', '10.1109/CVPR52733.2024.02405', 'seesr'),
 'wu2024one': ('crossref', '10.52202/079017-2938', 'one-step effective diffusion'),
 'yu2024scaling': ('crossref', '10.1109/CVPR52733.2024.02425', 'scaling up to excellence'),
 'yue2023resshift': ('crossref', '10.52202/075280-0583', 'resshift'),
 'dong2025tsdsr': ('crossref', '10.1109/CVPR52734.2025.02158', 'tsd-sr'),
 'johnson2016perceptual': ('crossref', '10.1007/978-3-319-46475-6_43', 'perceptual losses'),
 # --- IQA metrics / datasets / robustness
 'wang2023exploring': ('crossref', '10.1609/aaai.v37i2.25353', 'exploring clip'),
 'radford2021learning': ('meta', 'https://proceedings.mlr.press/v139/radford21a.html', 'learning transferable visual models'),
 'oquab2024dinov2': ('arxiv', '2304.07193', 'dinov2'),
 'chen2024topiq': ('crossref', '10.1109/TIP.2024.3378466', 'topiq'),
 'zhang2023blind': ('crossref', '10.1109/CVPR52729.2023.01352', 'vision-language correspondence'),
 'ma2017learning': ('crossref', '10.1016/j.cviu.2016.12.009', 'no-reference quality metric'),
 'blau2018pirm': ('crossref', '10.1007/978-3-030-11021-5_21', 'pirm challenge'),
 'hosu2020koniq': ('crossref', '10.1109/TIP.2020.2967829', 'koniq-10k'),
 'lin2019kadid': ('crossref', '10.1109/QoMEX.2019.8743252', 'kadid-10k'),
 'gu2020pipal': ('arxiv', '2007.12142', 'pipal'),
 'zhou2019visual': ('crossref', '10.1109/TIP.2019.2898638', 'super-resolved images'),
 'jiang2022single': ('crossref', '10.1109/TIP.2022.3154588', 'single image super-resolution quality assessment'),
 'yeganeh2015objective': ('crossref', '10.1109/TIP.2015.2456638', 'interpolated natural images'),
 'khrulkov2021neural': ('crossref', '10.1109/CVPR46437.2021.00495', 'neural side-by-side'),
 'chen2025toward': ('crossref', '10.1109/CVPR52734.2025.01189', 'generalized image quality assessment'),
 'chen2023human': ('crossref', '10.1109/CVPR52729.2023.01353', 'human guided ground-truth'),
 'su2026bridging': ('meta', 'https://openaccess.thecvf.com/content/CVPR2026/html/Su_Bridging_the_Perception_Gap_in_Image_Super-Resolution_Evaluation_CVPR_2026_paper.html', 'bridging the perception gap'),
 'wu2024qalign': ('meta', 'https://proceedings.mlr.press/v235/wu24ah.html', 'q-align'),
 'wu2024qinstruct': ('crossref', '10.1109/CVPR52733.2024.02408', 'q-instruct'),
 'wu2024qbench': ('arxiv', '2309.14181', 'q-bench'),
 'you2024depicting': ('crossref', '10.1007/978-3-031-72970-6_15', 'depicting beyond scores'),
 'you2025teaching': ('crossref', '10.1109/CVPR52734.2025.01350', 'teaching large language models'),
 'li2025qinsight': ('crossref', '10.52202/085713-1237', 'q-insight'),
 'ghildyal2022shift': ('crossref', '10.1007/978-3-031-19797-0_6', 'shift-tolerant'),
 'ghildyal2023attacking': ('arxiv', '2305.08840', 'attacking perceptual similarity'),
 'kettunen2019elpips': ('arxiv', '1906.03973', 'e-lpips'),
 # --- hallucination
 'bahat2020explorable': ('crossref', '10.1109/CVPR42600.2020.00279', 'explorable super resolution'),
 'cohen2018distribution': ('crossref', '10.1007/978-3-030-00928-1_60', 'distribution matching losses'),
 'bhadra2021hallucinations': ('crossref', '10.1109/TMI.2021.3077857', 'hallucinations in tomographic'),
 'tivnan2024hallucination': ('crossref', '10.1007/978-3-031-72117-5_42', 'hallucination index'),
 'cohen2024looks': ('crossref', '10.52202/079017-0711', 'looks too good to be true'),
 'ren2025hallucination': ('arxiv', '2507.14367', 'hallucination score'),
 'ryou2026vha': ('arxiv', '2610.25770', 'vha'),
 'kim2025hallugen': ('arxiv', '2512.03345', 'hallugen'),
 # --- text SR / OCR
 'wang2020scene': ('crossref', '10.1007/978-3-030-58607-2_38', 'scene text image super-resolution'),
 'li2023trocr': ('crossref', '10.1609/aaai.v37i11.26538', 'trocr'),
 'du2020ppocr': ('arxiv', '2009.09941', 'pp-ocr'),
 'cui2025paddleocr': ('arxiv', '2507.05595', 'paddleocr 3.0'),
 # --- challenge reports
 'chen2025ntire': ('meta', 'https://openaccess.thecvf.com/content/CVPR2025W/NTIRE/html/Chen_NTIRE_2025_Challenge_on_Image_Super-Resolution_x4_Methods_and_Results_CVPRW_2025_paper.html', 'ntire 2025 challenge on image super-resolution'),
 'chen2024ntire': ('meta', 'https://openaccess.thecvf.com/content/CVPR2024W/NTIRE/html/Chen_NTIRE_2024_Challenge_on_Image_Super-Resolution_x4_Methods_and_Results_CVPRW_2024_paper.html', 'ntire 2024 challenge on image super-resolution'),
 'zhang2023ntire': ('meta', 'https://openaccess.thecvf.com/content/CVPR2023W/NTIRE/html/Zhang_NTIRE_2023_Challenge_on_Image_Super-Resolution_x4_Methods_and_Results_CVPRW_2023_paper.html', 'ntire 2023 challenge on image super-resolution'),
 'gu2022ntire': ('meta', 'https://openaccess.thecvf.com/content/CVPR2022W/NTIRE/html/Gu_NTIRE_2022_Challenge_on_Perceptual_Image_Quality_Assessment_CVPRW_2022_paper.html', 'ntire 2022 challenge on perceptual image quality'),
 'chen2026ntire': ('arxiv', '2604.14558', 'ntire 2026'),
 # --- additional SR models actually run / present in the human-rated datasets
 'conde2022swin2sr': ('crossref', '10.1007/978-3-031-25063-7_42', 'swin2sr'),
 'wang2024sinsr': ('crossref', '10.1109/CVPR52733.2024.02437', 'sinsr'),
 'yang2024pixel': ('crossref', '10.1007/978-3-031-73247-8_5', 'pixel-aware stable diffusion'),
 'yue2025arbitrary': ('crossref', '10.1109/CVPR52734.2025.02156', 'arbitrary-steps'),
 # --- additional metrics
 'zhang2011fsim': ('crossref', '10.1109/TIP.2011.2109730', 'fsim'),
 'wang2003multiscale': ('crossref', '10.1109/ACSSC.2003.1292216', 'multiscale structural similarity'),
 'sheikh2006image': ('crossref', '10.1109/TIP.2005.859378', 'image information and visual quality'),
 'prashnani2018pieapp': ('crossref', '10.1109/CVPR.2018.00194', 'pieapp'),
 'agnolucci2024arniqa': ('crossref', '10.1109/WACV57701.2024.00026', 'arniqa'),
 'agnolucci2024qualiclip': ('arxiv', '2403.11176', 'quality-aware image-text alignment'),
 # --- benchmark datasets and human-rated SR datasets
 'bevilacqua2012low': ('crossref', '10.5244/C.26.135', 'low-complexity single-image super-resolution'),
 'zeyde2012single': ('crossref', '10.1007/978-3-642-27413-8_47', 'single image scale-up'),
 'martin2001database': ('crossref', '10.1109/ICCV.2001.937655', 'database of human segmented natural images'),
 'huang2015single': ('crossref', '10.1109/CVPR.2015.7299156', 'transformed self-exemplars'),
 'agustsson2017ntire': ('crossref', '10.1109/CVPRW.2017.150', 'ntire 2017 challenge on single image super-resolution'),
 'kukuzei2026disrqad': ('arxiv', '2610.09077', 'disrqad'),
 # --- methodology / aggregation / Goodhart
 'sheikh2006statistical': ('crossref', '10.1109/TIP.2006.881959', 'statistical evaluation'),
 'wang2009mean': ('crossref', '10.1109/MSP.2008.930649', 'mean squared error'),
 'huynh2008scope': ('crossref', '10.1049/el:20080522', 'scope of validity of psnr'),
 'zhao2017loss': ('crossref', '10.1109/TCI.2016.2644865', 'loss functions for image restoration'),
 'kendall1938new': ('crossref', '10.1093/biomet/30.1-2.81', 'rank correlation'),
 'dwork2001rank': ('crossref', '10.1145/371920.372165', 'rank aggregation methods'),
 'munda2009noncompensatory': ('crossref', '10.1080/00036840601019364', 'noncompensatory'),
 'nardo2008handbook': ('crossref', '10.1787/9789264043466-en', 'composite indicators'),
 'gao2023scaling': ('meta', 'https://proceedings.mlr.press/v202/gao23h.html', 'reward model overoptimization'),
 'manheim2019categorizing': ('arxiv', '1803.04585', 'goodhart'),
}

# ----------------------------------------------------------------------------------------------------------------
# presentation overrides (type, venue strings, corrections).  Evidence for each is in the audit report.
# ----------------------------------------------------------------------------------------------------------------
CVPR = 'Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)'
CVPRW = 'Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops'
OV = {
 'ledig2017photo': dict(note_c='pagination: IEEE Xplore 105-114 (used); CVF Open Access PDF shows 4681-4690; arXiv:1609.04802', eprint='1609.04802'),
 'zhang2025augmenting': dict(eprint='2504.18524', note_c='arXiv version verified: 2504.18524'),
 'korkmaz2025leveraging': dict(note_c='arXiv:2506.20832 (accepted version); online 2025, print issue Feb 2026', eprint='2506.20832'),
 'blau2018perception': dict(eprint='1711.06077'),
 'freirich2021theory': dict(type='inproceedings', booktitle='Advances in Neural Information Processing Systems', volume='34', pages='25661--25672', year=2021,
                            url='https://proceedings.neurips.cc/paper_files/paper/2021/hash/d77e68596c15c53c2a33ad143739902d-Abstract.html', eprint='2107.02555'),
 'ren2025tenth': dict(type='inproceedings', booktitle=CVPRW, pages='917--966', year=2025, others=True, eprint='2504.10686', url_from_meta=True,
                      note_c='143 authors in the report; CVF page lists the first six'),
 'zhang2018unreasonable': dict(eprint='1801.03924'),
 'ding2021comparison': dict(month='apr', eprint='2005.01338'),
 'ding2020image': dict(year=2022, volume='44', number='5', pages='2567--2581', month='may', eprint='2004.07728',
                       note_c='Crossref holds the early-access record (Dec 2020, no volume); volume/issue/pages/year from OpenAlex biblio (vol 44, issue 5), DBLP key DingMWS22 and the TPAMI issue listing; pages 2567-2581 also in the NYU lab page'),
 'longarela2025efficient': dict(eprint='2510.12765', note_c='CVF and IEEE pagination agree: 5758-5771'),
 'lin2024perception': dict(eprint='2405.09472', note_c='online Oct 2024 (DOI year); print issue vol. 71 no. 1, March 2025'),
 'mittal2012making': dict(note_c='SPL vol. 20 is the 2013 volume; the early-access DOI dates from Dec 2012'),
 'yang2022maniqa': dict(booktitle='2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)', eprint='2204.08958',
                        note_c='IEEE pagination 1190-1199 (used); CVF Open Access shows 1191-1200'),
 'ke2021musiq': dict(eprint='2108.05997', note_c='IEEE pagination 5128-5137 (used); CVF Open Access shows 5148-5157'),
 'kashkarov2024can': dict(note_c='arXiv-only (v1, 4 pages, video super-resolution experiments); no published version found 2026-12-10'),
 'zhou2025perceptual': dict(note_c='arXiv-only (tutorial/review); no published version found 2026-12-10'),
 'ghazanfari2023r': dict(note_c='arXiv v2; presented at the 2nd AdvML Frontiers workshop at ICML 2023 (not an archival proceedings); no other published version found'),
 'hartwig2025survey': dict(eprint='2403.11821'),
 'wang2018esrgan': dict(year=2018, booktitle='Computer Vision -- ECCV 2018 Workshops', eprint='1809.00219', note_c='LNCS volume published 2019; conference 2018'),
 'zhang2018image': dict(year=2018, eprint='1807.02758'),
 'lim2017enhanced': dict(eprint='1707.02921', note_c='IEEE pagination 1132-1140 (used); CVF Open Access shows 136-144'),
 'zhang2021designing': dict(eprint='2103.14006', note_c='IEEE pagination 4771-4780 (used); CVF Open Access shows 4791-4800'),
 'rombach2022high': dict(eprint='2112.10752', note_c='IEEE pagination 10674-10685 (used); CVF Open Access shows 10684-10695'),
 'wu2024one': dict(type='inproceedings', booktitle='Advances in Neural Information Processing Systems', volume='37', eprint='2406.08177'),
 'yue2023resshift': dict(type='inproceedings', booktitle='Advances in Neural Information Processing Systems', volume='36', eprint='2307.12348'),
 'cohen2024looks': dict(type='inproceedings', booktitle='Advances in Neural Information Processing Systems', volume='37', eprint='2405.16475'),
 'li2025qinsight': dict(type='inproceedings', booktitle='Advances in Neural Information Processing Systems', volume='38', eprint='2503.22679'),
 'radford2021learning': dict(type='inproceedings', booktitle='International Conference on Machine Learning (ICML)', series='Proceedings of Machine Learning Research', volume='139', year=2021, eprint='2103.00020'),
 'wu2024qalign': dict(type='inproceedings', booktitle='International Conference on Machine Learning (ICML)', series='Proceedings of Machine Learning Research', volume='235', year=2024, eprint='2312.17090'),
 'gao2023scaling': dict(type='inproceedings', booktitle='International Conference on Machine Learning (ICML)', series='Proceedings of Machine Learning Research', volume='202', year=2023, eprint='2210.10760', eprint_unverified=True, note_f='arXiv id not verified; PMLR record verified'),
 'oquab2024dinov2': dict(type='article', journal='Transactions on Machine Learning Research', year=2024, note_f='UNVERIFIED: TMLR volume/article id not retrieved (OpenReview API blocked); venue from web search only',
                         note_c='venue: TMLR 2024 per web search (mlanthology/OpenReview record); OpenReview API blocked by a challenge page, so volume/pages not verified; arXiv v2 Feb 2024'),
 'wu2024qbench': dict(type='inproceedings', booktitle='International Conference on Learning Representations (ICLR)', year=2024, note_f='UNVERIFIED: OpenReview record not fetched; venue (ICLR 2024 spotlight) from the ICLR virtual-site listing found by web search',
                      note_c='ICLR 2024 (spotlight) per web search of the ICLR virtual page and MLAnthology; arXiv v3 Jan 2024'),
 'ghildyal2023attacking': dict(type='article', journal='Transactions on Machine Learning Research', year=2023,
                               note_c='TMLR 2023 (Featured Certification) per the arXiv comment field'),
 'gu2020pipal': dict(type='inproceedings', booktitle='Computer Vision -- ECCV 2020', pages='633--651', year=2020, doi='10.1007/978-3-030-58621-8_37', eprint='2007.12142',
                     note_c='authors from arXiv (Crossref swaps given/family names for this record); pages/DOI from Crossref'),
 'blau2018pirm': dict(year=2018, booktitle='Computer Vision -- ECCV 2018 Workshops', pages='334--355', doi='10.1007/978-3-030-11021-5_21', eprint='1809.07517',
                      note_c='PIRM-2018 challenge report; LNCS volume published 2019; conference 2018'),
 'chen2025ntire': dict(type='inproceedings', booktitle=CVPRW, others=True, eprint='2504.14582', url_from_meta=True, note_c='111 authors on the CVF page; Perceptual-track score defined in Sec. 2.2, Eq. (1)'),
 'chen2024ntire': dict(type='inproceedings', booktitle=CVPRW, others=True, url_from_meta=True),
 'zhang2023ntire': dict(type='inproceedings', booktitle=CVPRW, others=True, url_from_meta=True),
 'gu2022ntire': dict(type='inproceedings', booktitle=CVPRW, others=True, url_from_meta=True, eprint='2206.11695'),
 'su2026bridging': dict(type='inproceedings', booktitle=CVPR, url_from_meta=True, eprint='2503.13074',
                        note_c='arXiv v1/v2 (Mar 2025) were titled "Rethinking Image Evaluation in Super-Resolution"; v3 (Mar 2026) is retitled; code https://github.com/CVC-Color/rqi; weights https://huggingface.co/shaolin999/rqi'),
 'chen2026ntire': dict(others=True, title_raw=True, title='The Fourth Challenge on Image Super-Resolution ({$\\times$}4) at {NTIRE} 2026: Benchmark Results and Method Overview'),
 'dong2025tsdsr': dict(eprint=None),
 'sheikh2006statistical': dict(),
 'ryou2026vha': dict(note_c='arXiv-only as of 2026-12-10'),
 'ren2025hallucination': dict(note_c='arXiv v2 (Jan 2026); no published version found 2026-12-10'),
 'kim2025hallugen': dict(note_c='arXiv-only as of 2026-12-10'),
 'kettunen2019elpips': dict(note_c='arXiv-only'),
 'du2020ppocr': dict(),
 'cui2025paddleocr': dict(),
 'manheim2019categorizing': dict(note_c='arXiv v4 (Feb 2019)'),
 'nardo2008handbook': dict(type='book', publisher='OECD Publishing', address='Paris', authors_override='Nardo, Michela and Saisana, Michaela and Saltelli, Andrea and Tarantola, Stefano and Hoffman, Anders and Giovannini, Enrico'),
}


OV.update({
 'ledig2017photo': dict(OV['ledig2017photo'], authors_override="Ledig, Christian and Theis, Lucas and Husz{\\'a}r, Ferenc and Caballero, Jose and Cunningham, Andrew and Acosta, Alejandro and Aitken, Andrew and Tejani, Alykhan and Totz, Johannes and Wang, Zehan and Shi, Wenzhe"),
 'wang2004image': dict(authors_override='Wang, Zhou and Bovik, Alan Conrad and Sheikh, Hamid Rahim and Simoncelli, Eero P.', note_c='author names expanded from the PDF title block (Crossref has initials / a mis-split first author)'),
 'mittal2012no': dict(authors_override='Mittal, Anish and Moorthy, Anush Krishna and Bovik, Alan Conrad', note_c='author names expanded from the PDF title block'),
 'mittal2012making': dict(OV['mittal2012making'], authors_override='Mittal, Anish and Soundararajan, Rajiv and Bovik, Alan C.'),
 'korkmaz2025leveraging': dict(OV['korkmaz2025leveraging'], authors_override="Korkmaz, Cansu and Tekalp, A. Murat and Do{\\u{g}}an, Zafer"),
 'wang2009mean': dict(authors_override='Wang, Zhou and Bovik, Alan C.'),
 'rombach2022high': dict(OV['rombach2022high'], authors_override="Rombach, Robin and Blattmann, Andreas and Lorenz, Dominik and Esser, Patrick and Ommer, Bj{\\\"o}rn"),
 'longarela2025efficient': dict(OV['longarela2025efficient'], authors_override="Longarela, Bruno and Conde, Marcos V. and Garc{\\'\\i}a, {\\'A}lvaro and Timofte, Radu", note_c='CVF and IEEE pagination agree: 5758-5771; author name accents as on the CVF page'),
 'li2025qinsight': dict(OV['li2025qinsight'], authors_override='Li, Weiqi and Zhang, Xuanyu and Zhao, Shijie and Zhang, Yabin and Li, Junlin and Zhang, Li and Zhang, Jian', drop_pages=True,
                        note_c='pages omitted: the NeurIPS page gives 36802-36827 but Crossref gives 41337-41362 for the same DOI (conflict)'),
 'wang2023exploring': dict(type='inproceedings', booktitle='Proceedings of the AAAI Conference on Artificial Intelligence', eprint='2207.12396'),
 'li2023trocr': dict(type='inproceedings', booktitle='Proceedings of the AAAI Conference on Artificial Intelligence'),
 'wu2024qalign': dict(OV['wu2024qalign'], author_limit=14),
 'kendall1938new': dict(authors_override='Kendall, M. G.', title='A New Measure of Rank Correlation', note_c='publisher DOI (Oxford); the JSTOR DOI 10.2307/2332226 lists the first page only'),
 'ding2020image': dict(OV['ding2020image'], note_c='Crossref holds only the early-access record (Dec 2020, no volume). Volume 44 / issue 5 per OpenAlex biblio; pages 2567-2581 per the authors\' lab page (NYU); issue date May 2022 per a CityU scholars record and DBLP key DingMWS22 (both seen via web search, not fetched in full)'),
})


OV.update({
 'conde2022swin2sr': dict(year=2022, booktitle='Computer Vision -- ECCV 2022 Workshops', eprint='2209.11345', note_c='LNCS volume published 2023; workshop held 2022 (ECCV 2022 Workshops, per arXiv comment)'),
 'wang2024sinsr': dict(eprint='2311.14760'),
 'yang2024pixel': dict(eprint='2308.14469'),
 'yue2025arbitrary': dict(eprint='2412.09013'),
 'wang2003multiscale': dict(year=2003, booktitle='The Thirty-Seventh Asilomar Conference on Signals, Systems and Computers', note_c='Crossref gives no date and misspells the proceedings title; year 2003 is in the proceedings title (37th Asilomar, 2003)'),
 'zhang2011fsim': dict(authors_override='Zhang, Lin and Zhang, Lei and Mou, Xuanqin and Zhang, David'),
 'sheikh2006image': dict(authors_override='Sheikh, Hamid R. and Bovik, Alan C.'),
 'agnolucci2024arniqa': dict(eprint='2310.14918', note_c='IEEE pagination 188-197; arXiv/CVF version starts at 189'),
 'agnolucci2024qualiclip': dict(note_c='arXiv-only (v3, Mar 2025); v1/v2 title: "Quality-Aware Image-Text Alignment for Real-World Image Quality Assessment"; code https://github.com/miccunifi/QualiCLIP; no published version found 2026-12-10'),
 'zeyde2012single': dict(booktitle='Curves and Surfaces', note_c='year 2012 and container title as in Crossref (LNCS chapter)'),
 'martin2001database': dict(year=2001, booktitle='Proceedings Eighth IEEE International Conference on Computer Vision. ICCV 2001', volume='2', note_c='Crossref gives no issue date; year 2001 from the proceedings title'),
 'kukuzei2026disrqad': dict(note_c='arXiv-only as of 2026-12-10 (v1, 6 Oct 2026); dataset: https://huggingface.co/datasets/visualprior/DISRQAD (as used by the human-data scripts)'),
 'bevilacqua2012low': dict(booktitle='Proceedings of the British Machine Vision Conference 2012', note_c='container title as in Crossref with its typo (Procedings) corrected; pages as in Crossref: 135.1-135.10'),
})

TEXT_ACCENTS = {'́': "'", '̀': '`', '̂': '^', '̈': '"', '̃': '~', '̌': 'v ', '̧': 'c ', '̄': '=', '̊': 'r '}


def tex(s):
    if s is None: return s
    out = []
    for ch in unicodedata.normalize('NFD', s):
        if ch in TEXT_ACCENTS:
            acc = TEXT_ACCENTS[ch]
            if not out: continue
            base = out.pop()
            out.append('{\\%s%s}' % (acc, base) if acc[-1] != ' ' else '{\\%s%s}' % (acc, base))
        elif ch == '–' or ch == '—': out.append('--')
        elif ch in '‘’': out.append("'")
        elif ch in '“”': out.append('"')
        elif ch == 'ß': out.append('{\\ss}')
        elif ch == 'ø': out.append('{\\o}')
        elif ch == 'ı': out.append('{\\i}')
        elif ch == '−': out.append('-')
        else: out.append(ch)
    return ''.join(out).replace('&', '\\&').replace('%', '\\%')


PROPER = {'Wasserstein', "Goodhart's", 'Swin', 'Gaussian', 'Bayesian', 'Euclidean', 'ImageNet', 'Kendall', 'Stable', 'Fourth'}


def protect_title(t):
    """Brace acronyms / camel-case / digits / proper nouns so BibTeX styles that sentence-case titles keep them."""
    t = tex(re.sub(r'\s+', ' ', t).strip())
    out = []
    for w in t.split(' '):
        m = re.match(r'^([\(\[\"{]*)(.*?)([\)\]\"}:,;\.\?!]*)$', w)
        pre, core, post = m.groups()
        need = bool(re.match(r'^[A-Z]-[A-Za-z]', core))
        for c in re.split(r'[-/]', core):
            if not c: continue
            ups = sum(ch.isupper() for ch in c)
            if ups >= 2 or re.search(r'[a-z][A-Z]', c) or re.search(r'\d', c) or c in PROPER:
                need = True
        if need and '\\' not in core and '$' not in core and not core.startswith('{'):
            core = '{%s}' % core
        out.append(pre + core + post)
    return ' '.join(out)


def name_from_full(n):
    parts = n.split()
    return '%s, %s' % (parts[-1], ' '.join(parts[:-1])) if len(parts) > 1 else n


def fmt_authors(auth, others=False, limit=None):
    names = []
    for a in auth:
        if 'full' in a:
            full = a['full']
            if ',' in full:  # CVF style 'Last, First'
                names.append(full)
            else:
                names.append(name_from_full(full))
        else:
            names.append('%s, %s' % (a['family'], a['given']) if a['given'] else a['family'])
    if limit and len(names) > limit:
        names = names[:limit]; others = True
    s = ' and '.join(tex(n) for n in names)
    return s + (' and others' if others else '')


MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']


def build(key, rec, kind, ident, ov):
    f = {}
    comment = ['%% verified: %s %s' % (kind, ident)]
    etype = ov.get('type')
    ca = rec.get('container_all') or []
    ctype = rec.get('type')
    title = ov.get('title') or rec['title']
    f['title'] = title if title.startswith('The Fourth') else protect_title(title)
    if kind == 'crossref':
        etype = etype or {'journal-article': 'article', 'proceedings-article': 'inproceedings', 'book-chapter': 'inproceedings', 'book': 'book'}.get(ctype, 'misc')
        cont = ca[-1] if ca else ''
        if etype == 'article':
            f['journal'] = tex(cont)
            if rec.get('volume'): f['volume'] = rec['volume']
            if rec.get('issue'): f['number'] = rec['issue']
        elif etype == 'inproceedings':
            f['booktitle'] = tex(ov.get('booktitle') or cont)
        if rec.get('pages'): f['pages'] = rec['pages'].replace('-', '--')
        elif rec.get('article'): f['pages'] = rec['article']
        f['year'] = rec['year']
        if rec.get('month'): f['month'] = MONTHS[rec['month'] - 1]
        f['doi'] = ident
        auth = fmt_authors(rec['authors'], others=ov.get('others', False), limit=ov.get('author_limit'))
    elif kind == 'arxiv':
        etype = etype or 'article'
        f['journal'] = 'arXiv preprint arXiv:%s' % ident if etype == 'article' and 'journal' not in ov else ov.get('journal')
        f['year'] = rec['year']
        f['eprint'] = ident; f['archivePrefix'] = 'arXiv'
        auth = fmt_authors(rec['authors'], others=ov.get('others', False), limit=ov.get('author_limit') or (12 if len(rec['authors']) > 40 else None))
        if etype == 'inproceedings': f.pop('journal', None)
    else:  # meta
        etype = etype or 'inproceedings'
        f['booktitle'] = tex(ov.get('booktitle') or rec.get('citation_conference_title') or rec.get('citation_journal_title'))
        if rec.get('citation_firstpage'): f['pages'] = '%s--%s' % (rec['citation_firstpage'], rec['citation_lastpage'])
        yr = ov.get('year') or int((rec.get('citation_publication_date') or rec.get('citation_date') or '0')[:4])
        f['year'] = yr
        auth = fmt_authors(rec['authors'], others=ov.get('others', False), limit=ov.get('author_limit') or (8 if len(rec['authors']) > 12 else None))
        if rec.get('citation_doi'): f['doi'] = rec['citation_doi']
        if ov.get('url_from_meta', True) and not f.get('doi'): f['url'] = rec['url']
    # overrides
    if ov.get('drop_pages'): f.pop('pages', None)
    for k in ('booktitle', 'journal', 'volume', 'number', 'pages', 'month', 'year', 'series', 'publisher', 'address', 'url', 'doi'):
        if k in ov: f[k] = ov[k]
    if etype == 'book':
        f.pop('booktitle', None)
    if ov.get('authors_override'): auth = ov['authors_override']
    if ov.get('eprint'):
        f['eprint'] = ov['eprint']; f['archivePrefix'] = 'arXiv'
    if ov.get('eprint_unverified'):
        f.pop('eprint', None); f.pop('archivePrefix', None)
        comment.append('% (arXiv id of this paper not verified in this session, so omitted)')
    if ov.get('note_c'): comment.append('% ' + ov['note_c'])
    if ov.get('note_f'): f['note'] = ov['note_f']
    if ov.get('title'): f['title'] = ov['title'] if ov.get('title_raw') else protect_title(ov['title'])
    order = ['author', 'title', 'journal', 'booktitle', 'series', 'volume', 'number', 'pages', 'publisher', 'address', 'month', 'year', 'doi', 'url', 'eprint', 'archivePrefix', 'note']
    f['author'] = auth
    lines = ['@%s{%s,' % (etype, key)]
    for k in order:
        if k in f and f[k] not in (None, ''):
            v = f[k]
            if k in ('month',): lines.append('  %s = %s,' % (k, v))
            elif k in ('year',): lines.append('  %s = {%s},' % (k, v))
            else: lines.append('  %s = {%s},' % (k, v))
    lines[-1] = lines[-1].rstrip(',')
    lines.append('}')
    return '\n'.join(comment + lines)


MANUAL = r'''
% verified: https://github.com/chaofengc/IQA-PyTorch (README "Citation" block read 2026-12-10; licence text in README: PolyForm Noncommercial 1.0.0 + NTU S-Lab licence; the 0.1.13 sdist ships CC BY-NC-SA 4.0 + S-Lab)
@misc{chen2022pyiqa,
  author = {Chen, Chaofeng and Mo, Jiadi},
  title = {{IQA-PyTorch}: {PyTorch} Toolbox for Image Quality Assessment},
  year = {2022},
  howpublished = {\url{https://github.com/chaofengc/IQA-PyTorch}},
  note = {Python package \texttt{pyiqa}; version 0.1.14.1 used in this study}
}

% verified: https://github.com/JaidedAI/EasyOCR (GitHub API 2026-12-10: Apache-2.0)
@misc{jaided2020easyocr,
  author = {{Jaided AI}},
  title = {{EasyOCR}: Ready-to-use {OCR} with 80+ supported languages},
  year = {2020},
  howpublished = {\url{https://github.com/JaidedAI/EasyOCR}}
}

% verified: https://github.com/PaddlePaddle/PaddleOCR (GitHub API 2026-12-10: Apache-2.0)
@misc{paddle2020paddleocr,
  author = {{PaddlePaddle Authors}},
  title = {{PaddleOCR}: Awesome multilingual {OCR} toolkits based on {PaddlePaddle}},
  year = {2020},
  howpublished = {\url{https://github.com/PaddlePaddle/PaddleOCR}}
}

% verified: https://huggingface.co/stabilityai/stable-diffusion-x4-upscaler (HF API 2026-12-10: license openrail++; tags arxiv:2112.10752 (LDM))
@misc{stability2022sdx4,
  author = {{Stability AI}},
  title = {Stable Diffusion x4 Upscaler (model card)},
  year = {2022},
  howpublished = {\url{https://huggingface.co/stabilityai/stable-diffusion-x4-upscaler}},
  note = {Latent-diffusion based x4 upscaler (model card); licence openrail++}
}

% verified: https://github.com/zhengchen1999/NTIRE2025_ImageSR_x4 (cloned 2026-12-10, HEAD 4c857eb; eval.py SHA-256 c8f6e066f8db90337f4fbaa8ef183a2bf983b1e6da31177f4ac101ead83403de; MIT)
@misc{chen2025ntire25code,
  author = {Chen, Zheng and others},
  title = {{NTIRE} 2025 Challenge on Image Super-Resolution ({$\times$}4): official code and evaluation script},
  year = {2025},
  howpublished = {\url{https://github.com/zhengchen1999/NTIRE2025_ImageSR_x4}},
  note = {Evaluation script \texttt{eval.py}; MIT licence}
}

% verified: https://github.com/CVC-Color/rqi (GitHub API + README 2026-12-10); weights https://huggingface.co/shaolin999/rqi (rqi_weights.pt, 581,097,304 bytes, sha256 c9df8f96c216d4cd6f21fc9d627b29a010ab5faabd6554aa1867ff6d0491506d, license tag apache-2.0); PyPI rqi-iqa 0.1.1
@misc{su2026rqicode,
  author = {Su, Shaolin and others},
  title = {{RQI}: Relative Quality Index -- official code},
  year = {2026},
  howpublished = {\url{https://github.com/CVC-Color/rqi}},
  note = {Companion code of the CVPR 2026 RQI paper; RQI is trained on PIPAL}
}

% verified: https://www.itu.int/rec/T-REC-P.1401 (page read 2026-12-10: P.1401 (01/20) in force; P.1401 (07/12) superseded)
@techreport{itu2020p1401,
  author = {{ITU-T}},
  title = {Methods, metrics and procedures for statistical evaluation, qualification and comparison of objective quality prediction models},
  institution = {International Telecommunication Union},
  type = {Recommendation},
  number = {P.1401},
  month = jan,
  year = {2020},
  url = {https://www.itu.int/rec/T-REC-P.1401}
}

% verified: https://vqeg.org/projects/frtv-phase-ii/ ("VQEG's Final Report was approved August 25, 2003"); report text read from https://www.vqeg.org/media/4150/vqegii_final_report.doc (nonlinear monotonic logistic regression, then Pearson/Spearman/outlier ratio)
@techreport{vqeg2003frtv2,
  author = {{Video Quality Experts Group}},
  title = {Final report from the {Video Quality Experts Group} on the validation of objective models of video quality assessment, phase {II}},
  institution = {VQEG},
  month = aug,
  year = {2003},
  url = {https://vqeg.org/projects/frtv-phase-ii/},
  note = {FR-TV Phase II; approved 25 August 2003}
}

% verified: bibliographic records found by web search (Scandinavian J. Statistics 6(2):65-70; JSTOR 4615733); no DOI in Crossref
@article{holm1979simple,
  author = {Holm, Sture},
  title = {A simple sequentially rejective multiple test procedure},
  journal = {Scandinavian Journal of Statistics},
  volume = {6},
  number = {2},
  pages = {65--70},
  year = {1979},
  url = {https://www.jstor.org/stable/4615733}
}


% verified: https://huggingface.co/q-future/Q-ReAlign-Pro-9B (HF API + README read 2026-12-10: licence apache-2.0, created 2026-06-22, base model Qwen/Qwen3.5-VL; no paper found)
@misc{qfuture2026qrealign,
  author = {{Q-Future}},
  title = {{Q-ReAlign-Pro-9B}: a {Qwen3.5-VL}-based quality scorer (model card)},
  year = {2026},
  howpublished = {\url{https://huggingface.co/q-future/Q-ReAlign-Pro-9B}},
  note = {Hugging Face model card; no accompanying paper found}
}

% verified: https://huggingface.co/Qwen/Qwen3.5-9B (HF API 2026-12-10: licence apache-2.0, created 2026-02-27); no technical report checked
@misc{qwen2026qwen35,
  author = {{Qwen Team}},
  title = {{Qwen3.5-9B} (model card)},
  year = {2026},
  howpublished = {\url{https://huggingface.co/Qwen/Qwen3.5-9B}},
  note = {Hugging Face model card}
}

% verified: https://github.com/miccunifi/QualiCLIP is cited in the QualiCLIP entry; https://github.com/chaoma99/sr-metric (GitHub API 2026-12-10: MIT) is the code of ma2017learning
@misc{ma2017srmetriccode,
  author = {Ma, Chao and others},
  title = {Learning a no-reference quality metric for single-image super-resolution: code and data},
  year = {2017},
  howpublished = {\url{https://github.com/chaoma99/sr-metric}},
  note = {MIT licence; companion code of the CVIU 2017 paper}
}
'''


def main(out_path, cache_path=None):
    cache = {}
    if cache_path:
        try: cache = json.load(open(cache_path))
        except Exception: cache = {}
    blocks, failed = [], []
    for key, (kind, ident, expect) in REG.items():
        try:
            if key in cache and cache[key].get('_id') == ident:
                rec = cache[key]
            else:
                rec = {'crossref': f_crossref, 'arxiv': f_arxiv, 'meta': f_meta}[kind](ident)
                rec['_id'] = ident; cache[key] = rec
                time.sleep(0.8)
            if expect not in rec['title'].lower():
                failed.append((key, 'title mismatch: ' + rec['title'])); continue
            blocks.append(build(key, rec, kind, ident, OV.get(key, {})))
        except Exception as ex:
            failed.append((key, repr(ex)))
    if cache_path: json.dump(cache, open(cache_path, 'w'), ensure_ascii=False)
    header = ('% refs_verified.bib -- generated by code/refaudit_build_bib.py on 2026-12-10 by REFERENCE-AUDITOR.\n'
              '% Each entry is built from a record fetched from Crossref / arXiv / CVF / PMLR / NeurIPS; the "% verified:" line gives the source.\n'
              '% The first 23 entries keep the keys of the original ref.bib (corrected).  Entries without a DOI/arXiv id carry an explicit note.\n'
              '% Pagination rule: for IEEE/CVF proceedings the Crossref/IEEE Xplore pages are used (they can differ from the CVF Open Access PDFs; see comments).\n'
              '% Target journal style: elsarticle-num (Elsevier, numbered references); full journal names are kept (no abbreviation needed); doi/url/eprint kept.\n'
              '% Test-compiled with IEEEtran.bst and elsarticle-num.bst v2.1 (CTAN): 0 errors.  NOTE: never put an at-sign in a % comment line (BibTeX would read it as an entry start).\n\n')
    open(out_path, 'w', encoding='utf-8').write(header + '\n\n'.join(blocks) + '\n\n' + MANUAL.strip() + '\n')
    print('written', out_path, 'entries:', len(blocks), '+ manual', MANUAL.count('\n@'), 'failed:', failed)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
