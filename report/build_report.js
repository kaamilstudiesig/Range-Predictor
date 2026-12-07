// Builds the AAT project report (.docx). Run: node report/build_report.js [pages.json]
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  WidthType, ShadingType, BorderStyle, LevelFormat, PageNumber, Footer, Header, VerticalAlign,
} = require("docx");

const ROOT = path.resolve(__dirname);
const FIG = path.join(ROOT, "figures");
const SIZES = JSON.parse(fs.readFileSync(process.env.SIZES || "/tmp/claude-0/s/561315406080/scratchpad/sizes.json"));
const PAGES = process.argv[2] && fs.existsSync(process.argv[2]) ? JSON.parse(fs.readFileSync(process.argv[2])) : {};
const FONT = "Times New Roman";
const TITLE = "Range Predictor: Exploring News, Price and Macroeconomic Signals for Next-Day Stock Direction";
const SHORT_TITLE = "RANGE PREDICTOR";
const CONTENT_W = 9026; // A4 with 1" margins, in DXA

// ---------- helpers ----------
function runs(text, base = {}) {
  // **bold** and _italic_ inline markup
  const out = [];
  const re = /(\*\*[^*]+\*\*|__[^_]+__)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, ...base }));
    else out.push(new TextRun({ text: t.slice(2, -2), italics: true, font: FONT, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({
  alignment: opts.align || AlignmentType.JUSTIFIED,
  spacing: { after: opts.after ?? 120, line: 300, before: opts.before ?? 0 },
  keepNext: opts.keepNext,
  children: runs(text, { size: opts.size || 24, ...(opts.run || {}) }),
});
const C = (text, size = 24, bold = false, extra = {}) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: extra.after ?? 60, before: extra.before ?? 0 },
  children: [new TextRun({ text, font: FONT, size, bold, italics: extra.italics })],
});
const H1 = (text) => new Paragraph({
  heading: "Heading1", alignment: AlignmentType.CENTER, pageBreakBefore: true,
  spacing: { after: 300 }, children: [new TextRun({ text, font: FONT, size: 36, bold: true })],
});
const H2 = (text) => new Paragraph({
  heading: "Heading2", spacing: { before: 240, after: 120 }, keepNext: true,
  children: [new TextRun({ text, font: FONT, size: 28, bold: true })],
});
const H3 = (text) => new Paragraph({
  spacing: { before: 200, after: 100 }, keepNext: true,
  children: [new TextRun({ text, font: FONT, size: 24, bold: true })],
});
const B = (text, level = 0) => new Paragraph({
  numbering: { reference: "bullets", level }, alignment: AlignmentType.JUSTIFIED,
  spacing: { after: 60, line: 300 }, children: runs(text, { size: 24 }),
});
const N = (text, ref = "objectives") => new Paragraph({
  numbering: { reference: ref, level: 0 }, alignment: AlignmentType.JUSTIFIED,
  spacing: { after: 60, line: 300 }, children: runs(text, { size: 24 }),
});

let figNo = {}, tabNo = {};
function figure(file, chapter, caption, widthIn = 6.2) {
  figNo[chapter] = (figNo[chapter] || 0) + 1;
  const id = `Figure ${chapter}.${figNo[chapter]}`;
  const [w, h] = SIZES[file];
  let wpx = widthIn * 96, hpx = wpx * h / w;
  const maxH = 8.2 * 96;
  if (hpx > maxH) { hpx = maxH; wpx = hpx * w / h; }
  return {
    id,
    blocks: [
      new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
        children: [new ImageRun({ type: "png", data: fs.readFileSync(path.join(FIG, file)),
          transformation: { width: Math.round(wpx), height: Math.round(hpx) },
          altText: { title: id, description: caption, name: file } })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
        children: [new TextRun({ text: `${id}: `, bold: true, font: FONT, size: 22 }),
                   new TextRun({ text: caption, font: FONT, size: 22 })] }),
    ],
  };
}
const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(chapter, caption, headers, rows, widths) {
  tabNo[chapter] = (tabNo[chapter] || 0) + 1;
  const id = `Table ${chapter}.${tabNo[chapter]}`;
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, header, w, i) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    shading: header ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ alignment: i === 0 || !/^[-+−]?[\d.,%×]+/.test(String(t)) ? AlignmentType.LEFT : AlignmentType.RIGHT,
      children: runs(String(t), { size: 20, bold: header || undefined }) })],
  });
  return {
    id,
    blocks: [
      new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 80 },
        children: [new TextRun({ text: `${id}: `, bold: true, font: FONT, size: 22 }),
                   new TextRun({ text: caption, font: FONT, size: 22 })] }),
      new Table({
        width: { size: total, type: WidthType.DXA }, columnWidths: widths,
        rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, true, widths[i], i)) }),
               ...rows.map((r) => new TableRow({ cantSplit: true, children: r.map((v, i) => cell(v, false, widths[i], i)) }))],
      }),
      new Paragraph({ spacing: { after: 120 }, children: [] }),
    ],
  };
}
// Visualisation block in the format the template asks for
function viz(chapter, file, title, caption, why, pattern, indicates, conclusion, widthIn) {
  const f = figure(file, chapter, caption, widthIn);
  return [
    H3(`Visualisation: ${title}`),
    P(`This visualisation is shown in **${f.id}**.`, { keepNext: true }),
    ...f.blocks,
    P(`**Why this chart was selected:** ${why}`),
    P(`**Pattern observed:** ${pattern}`),
    P(`**What the pattern indicates:** ${indicates}`),
    P(`**Meaningful conclusion:** ${conclusion}`, { after: 200 }),
  ];
}
function shot(chapter, file, caption, intro, widthIn = 6.3) {
  const f = figure(file, chapter, caption, widthIn);
  return [P(intro.replace("{fig}", `**${f.id}**`), { keepNext: true }), ...f.blocks];
}

// ---------- front matter ----------
const logo = (file, w) => {
  const [iw, ih] = SIZES[file];
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 120 },
    children: [new ImageRun({ type: "png", data: fs.readFileSync(path.join(FIG, file)),
      transformation: { width: w, height: Math.round(w * ih / iw) },
      altText: { title: file, description: "Institution logo", name: file } })] });
};
const cover = [
  C("VISVESVARAYA TECHNOLOGICAL UNIVERSITY", 32, true, { after: 0 }),
  C("“JnanaSangama”, Belgaum -590014, Karnataka.", 20, true),
  logo("vtu.png", 80),
  C("AAT PROJECT REPORT", 26, true, { before: 120, after: 0 }),
  C("on", 26, true, { after: 200 }),
  C(TITLE, 32, true, { after: 240 }),
  C("Submitted by", 26, true, { after: 160, italics: true }),
  C("NAME1 (USN)", 26, true, { after: 0 }), C("NAME2 (USN)", 26, true, { after: 0 }),
  C("NAME3 (USN)", 26, true, { after: 0 }), C("NAME4 (USN)", 26, true, { after: 240 }),
  C("Under the Guidance of", 26, true, { italics: true, after: 0 }),
  C("Course faculty name", 26, true, { after: 0 }), C("Designation, BMSCE", 26, true, { after: 240 }),
  C("in partial fulfillment for the award of the degree of", 26, true, { italics: true, after: 0 }),
  C("BACHELOR OF ENGINEERING", 28, true, { after: 0 }), C("in", 20, true, { italics: true, after: 0 }),
  C("COMPUTER SCIENCE AND ENGINEERING", 26, true, { after: 200 }),
  logo("bms.png", 80),
  C("B. M. S. COLLEGE OF ENGINEERING", 28, true, { after: 0 }),
  C("(Autonomous Institution under VTU)", 20, true, { after: 0 }),
  C("BENGALURU-560019", 28, true, { after: 0 }), C("Sep-2026 to Jan-2027", 28, true, { after: 0 }),
];
const certificate = [
  new Paragraph({ pageBreakBefore: true, alignment: AlignmentType.CENTER, children: [new TextRun({ text: "B. M. S. College of Engineering,", font: FONT, size: 32, bold: true })] }),
  C("Bull Temple Road, Bangalore 560019", 22, true, { after: 0 }),
  C("(Affiliated To Visvesvaraya Technological University, Belgaum)", 22, false, { after: 0 }),
  C("Department of Computer Science and Engineering", 28, true),
  logo("bms.png", 80),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 200, after: 240 },
    children: [new TextRun({ text: "CERTIFICATE", font: FONT, size: 28, bold: true, underline: {} })] }),
  new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { line: 300 }, children: [
    ...runs(`This is to certify that the project work entitled “**${TITLE}**” carried out by **NAME1 (usn), NAME2 (usn), NAME3 (usn) AND NAME4 (usn)** who are bonafide students of **B. M. S. College of Engineering.** It is in partial fulfillment for the award of **Bachelor of Engineering in Computer Science and Engineering** of the Visvesvaraya Technological University, Belgaum during the year 2025-26. The AAT report has been approved as it satisfies the academic requirements in respect of **Data Exploration and Visualization (23CS5PCDEV)** work prescribed for the said degree.`, { size: 24 })] }),
  P("", { after: 900 }),
  P("Signature of the Guide", { align: AlignmentType.LEFT, after: 0 }),
  P("Course faculty name", { align: AlignmentType.LEFT, after: 0 }),
  P("Designation", { align: AlignmentType.LEFT, after: 0 }),
  P("BMSCE, Bengaluru", { align: AlignmentType.LEFT, after: 0 }),
];
const chapters = [
  "Abstract", "Introduction", "Problem Statement", "Objectives", "Dataset Description and Data Acquisition",
  "Tools and Technologies Used", "Data Preprocessing and Preparation",
  "Exploratory Data Analysis (EDA), Data Visualisation and Interpretation",
  "SDG (Sustainable Development Goal) Report", "Conclusion", "References",
];
const tocRows = chapters.map((c, i) => [`${i + 1}.`, c, String(PAGES[String(i + 1)] ?? "")]);
const tocW = [1000, 6826, 1200];
const toc = [
  new Paragraph({ pageBreakBefore: true, alignment: AlignmentType.CENTER, spacing: { after: 300 },
    children: [new TextRun({ text: "Table of Contents", font: FONT, size: 36, bold: true })] }),
  new Table({
    width: { size: 9026, type: WidthType.DXA }, columnWidths: tocW,
    rows: [["S.No", "Topic", "Page No"], ...tocRows].map((r, ri) => new TableRow({
      children: r.map((v, i) => new TableCell({
        borders, width: { size: tocW[i], type: WidthType.DXA },
        shading: ri === 0 ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" } : undefined,
        margins: { top: 80, bottom: 80, left: 120, right: 120 },
        children: [new Paragraph({ alignment: i === 1 ? AlignmentType.LEFT : AlignmentType.CENTER,
          children: [new TextRun({ text: v, font: FONT, size: 24, bold: ri === 0 })] })],
      })),
    })),
  }),
];

// ---------- body ----------
const body = [];
const add = (...xs) => xs.flat().forEach((x) => body.push(x));

// 1. Abstract
add(H1("1. Abstract"),
  P("This project, **Range Predictor**, is an exploratory and predictive study of whether financial news headlines, past price behaviour and macroeconomic indicators can tell us anything about the next-day direction (up or down) of 30 large US companies drawn from all 11 market sectors. Instead of trying to forecast an exact price, the project asks a simpler and more honest question: “Will this stock close higher tomorrow than it did today?”"),
  P("The topic matters because millions of retail investors, including a fast-growing number of young Indian investors in US stocks, are exposed every day to news, social media tips and “AI stock predictors” that claim high accuracy. Data exploration and visualisation are the right tools to check such claims, because they show how much signal the data really contains before any model is trusted."),
  P("Three datasets were combined: (i) **FNSPID** (Financial News and Stock Price Integration Dataset), from which 154,982 headlines for the 30 tickers between 2018 and 2023 were taken, plus 9,357 newer headlines from the **Alpaca News API** (April to November 2026); (ii) daily adjusted **open, high, low, close and volume** prices for 2018 to 2026 from Yahoo Finance (100,924 rows); and (iii) six daily **macro series** (S&P 500 ETF, VIX, 10-year Treasury yield, crude oil, US dollar index and gold, 2,244 trading days). Each headline was labelled with one of 7 market topics plus “other” and with a sentiment score, using a large language model teacher (Qwen2.5) distilled into a smaller FinBERT student, with a pretrained CPU classifier as fallback."),
  P("The work was done in Python (pandas, NumPy, Matplotlib, SciPy, scikit-learn, XGBoost, Hugging Face Transformers) in Jupyter and Kaggle notebooks. The analysis covers univariate distributions, bivariate relationships, correlation heatmaps, an event study around news, and a walk-forward XGBoost model compared against simple baselines. The results are presented on a live web dashboard and a TradingView indicator."),
  P("**Key insights:** daily returns have very fat tails (excess kurtosis 17.4, with extreme moves 6.4 times more frequent than a normal curve predicts); the S&P 500 and the VIX fear index move strongly in opposite directions (r = −0.79); next-day price levels are trivially predictable (R² = 0.9992) but next-day returns are not (R² = 0.0017); days with news are followed by larger moves (1.47% vs 1.29%); and negative headlines are followed by a dip of about −0.25% that recovers within five sessions."),
  P("**Main conclusion:** across all 22,590 out-of-sample predictions, the models reached about 51% directional accuracy, the same as always guessing “up”. Only a small set of high-confidence calls that used news was more accurate (67.9% hit rate in 2023), and this did not hold in the 2026 unseen period. The honest finding is that short-term stock direction is close to random, and news adds only a small, unstable edge."),
);

// 2. Introduction
add(H1("2. Introduction"),
  H2("2.1 Background of the Selected Topic"),
  P("A stock market is a place where shares of companies are bought and sold. The price of a share changes every second as buyers and sellers react to new information: company results, analyst opinions, interest-rate changes, oil prices, wars, product launches and many other events. Most of this information first appears as a **news headline**. The idea that news moves prices is old, and the Efficient Market Hypothesis (Fama, 1970) goes further: if prices already reflect all public information, then past prices and public news should not help anyone predict the next move."),
  P("In the last few years, two developments have reopened this question. First, large public datasets such as FNSPID now link millions of headlines to stock prices. Second, language models such as FinBERT and Qwen can read a headline and tag its topic and tone automatically, turning text into numbers that can be analysed with ordinary statistics."),
  H2("2.2 Importance of the Topic in Today’s Society"),
  P("Retail participation in markets has grown sharply. Trading apps make it easy to buy US stocks from India, and social media is full of “sure-shot” tips and AI tools that claim to forecast prices. Many beginners lose money because they over-trust such claims and do not know how much of market movement is simply noise. A careful, transparent study of what news and price data can and cannot predict is therefore useful not only for finance students but for ordinary savers."),
  H2("2.3 The Problem or Research Area Explored"),
  P("This project explores the link between **news headlines, price behaviour, macroeconomic conditions and next-day stock direction** for 30 large US companies. It studies how headlines are distributed across companies, topics and time; how stock returns behave; how macro indicators relate to each other and to stocks; and whether news topics or sentiment are followed by measurable price reactions."),
  H2("2.4 Why Data Exploration and Visualisation Are Useful for This Topic"),
  P("Financial data is noisy, and a model can easily appear accurate for the wrong reason. Exploration and visualisation help in three ways. First, they reveal the **shape of the data**: fat-tailed returns, missing news periods and outliers such as the negative oil price of April 2020. Second, they expose **misleading framings**: the scatter plot in Chapter 8 shows that predicting price levels looks almost perfect but carries no information. Third, they provide **honest baselines** (such as the share of days a stock goes up) against which any model must be judged. Charts make these points clear to readers who are not statisticians."),
);

// 3. Problem statement
add(H1("3. Problem Statement"),
  P("Investors are constantly told that news drives stock prices and that data-driven tools can predict the market. However, it is rarely shown, with clean data and fair testing, how much of a stock’s next-day movement can actually be explained by the news published about it, by its own recent price behaviour, or by the broader economy."),
  P("**The problem investigated in this project is:** using a combined dataset of 154,982 labelled financial news headlines, daily prices of 30 large US companies and six macroeconomic indicators (2018–2026), can data exploration and visualisation identify patterns, relationships and news effects that help explain or predict whether a stock will close higher on the next trading day, and how does any such signal compare with simple baselines such as “always predict up”?"),
  P("The study must avoid “look-ahead” mistakes (using information that would not have been available at the time), must judge results against honest baselines, and must report clearly when no reliable pattern exists."),
);

// 4. Objectives
add(H1("4. Objectives"),
  P("The ten specific objectives of this project are:"),
  N("To collect, clean and merge news, price and macroeconomic data into a single, leak-free daily dataset for 30 large US companies across all 11 market sectors."),
  N("To find what patterns exist in news coverage: which companies, sectors and months receive the most headlines, and how headlines are spread across topics and sentiment."),
  N("To describe the statistical behaviour of daily stock returns (mean, median, mode, spread, skewness, kurtosis and outliers) and test whether they follow a normal distribution."),
  N("To compare risk and growth across sectors using price paths and return box plots."),
  N("To identify which macroeconomic indicators move together and whether these relationships are stable over time."),
  N("To show why predicting the direction of the next-day move is a more meaningful problem than predicting the next-day price."),
  N("To find out whether days with more news, or news of a particular topic or sentiment, are followed by larger or directional price moves (event study)."),
  N("To find which factors (price, macro or news features) are most associated with the next-day outcome, using correlation and mutual information."),
  N("To look for significant trends, seasonal (day-of-week) patterns and volatility regimes in the data."),
  N("To derive meaningful conclusions by testing a walk-forward machine learning model against simple baselines, and to present the insights through an interactive dashboard."),
);

// 5. Dataset
const t51 = table(5, "Datasets used in the project", ["Dataset", "Source", "Rows × Columns", "Period"], [
  ["News headlines (FNSPID, filtered)", "Hugging Face: FNSPID_reduced", "154,982 × 4", "Jan 2018 – Dec 2023"],
  ["Labelled headlines (topic + sentiment)", "Derived (classifier on FNSPID)", "92,632 × 10", "Jan 2018 – Dec 2023"],
  ["New headlines (unseen test)", "Alpaca News API", "9,357 × 7", "Apr 2026 – Nov 2026"],
  ["Daily stock prices (OHLCV)", "Yahoo Finance (yfinance)", "100,924 × 7", "Jan 2018 – Dec 2026"],
  ["Macro indicators", "Yahoo Finance (yfinance)", "2,244 × 7", "Jan 2018 – Dec 2026"],
  ["Stock universe", "Derived (coverage ranking)", "30 × 4", "–"],
  ["Model feature table", "Derived (feature engineering)", "65,850 × 51", "Mar 2018 – Dec 2026"],
], [2700, 2600, 1800, 1926]);
const t52 = table(5, "Attributes of the price and macro datasets", ["Attribute", "Data type", "Description"], [
  ["date", "datetime", "Trading day (New York Stock Exchange calendar)"],
  ["ticker", "categorical (string)", "Stock symbol, e.g. AAPL, MSFT, XOM (45 symbols downloaded, 30 used + SPY)"],
  ["open / high / low / close", "numerical (float, USD)", "Split- and dividend-adjusted prices for the day"],
  ["volume", "numerical (float)", "Number of shares traded that day"],
  ["spy", "numerical (float, USD)", "SPY ETF close, a proxy for the S&P 500 index"],
  ["vix", "numerical (float, index points)", "CBOE Volatility Index, the market’s “fear gauge”"],
  ["tnx", "numerical (float, %)", "10-year US Treasury yield"],
  ["oil", "numerical (float, USD)", "WTI crude oil futures (can be negative, see Chapter 7)"],
  ["dxy", "numerical (float, index)", "US dollar index against major currencies"],
  ["gold", "numerical (float, USD)", "Gold futures price per ounce"],
], [2000, 2400, 4626]);
const t53 = table(5, "Attributes of the news datasets", ["Attribute", "Data type", "Description"], [
  ["id", "numerical (int)", "Stable headline identifier"],
  ["ts", "datetime (UTC)", "Publication time of the headline"],
  ["ticker", "categorical", "Company the headline is about"],
  ["title", "text", "Headline text, e.g. “Apple beats Q2 estimates…”"],
  ["category", "categorical (8 levels)", "earnings, analyst, corporate, regulatory_legal, operations, product_market, macro_sector, other"],
  ["cat_conf", "numerical (0–1)", "Classifier confidence in the category"],
  ["sentiment", "categorical / ordinal", "−1 negative, 0 neutral, +1 positive"],
  ["sent_score", "numerical (−1 to 1)", "Signed sentiment strength"],
  ["raw_label", "categorical", "Original classifier label, e.g. BULLISH_EARNINGS_BEAT_EXPECTATIONS_NEWS"],
  ["source, n_symbols (Alpaca only)", "categorical / int", "Publisher and number of tickers tagged in the article"],
], [2300, 2200, 4526]);
const t54 = table(5, "Groups of engineered features (46 model inputs)", ["Group", "Features", "Meaning"], [
  ["Price (15)", "ret_1, ret_5, ret_10, ret_20, vol_20, rsi_14, macd, macd_hist, dist_sma20, dist_sma50, volume_z20, hl_range, gap, rel_spy_5, dow", "Recent returns, volatility, momentum indicators, distance from moving averages, volume spikes, daily range, overnight gap, return relative to the market, day of week"],
  ["Macro (8)", "vix, vix_chg_5, tnx_chg_5, oil_ret_5, dxy_ret_5, gold_ret_5, spy_ret_1, spy_ret_5", "Level and recent change of fear, rates, oil, dollar, gold and the market"],
  ["News (23)", "has_news, n_news, n_news_5d, sent_mean, sent_sum, sent_sum_5d, sent_mean_5d, cat_<topic>, cat_<topic>_5d", "Daily and 5-day headline counts, average and total sentiment, counts per topic"],
  ["Targets", "ret_next, target_up", "Next-day return and whether it was positive (1) or not (0)"],
], [1400, 3900, 3726]);
add(H1("5. Dataset Description and Data Acquisition"),
  H2("5.1 Dataset Names and Sources"),
  P(`The project combines several public sources. They are summarised in **${t51.id}**.`), ...t51.blocks,
  H2("5.2 URLs and Download Links"),
  B("FNSPID (reduced, 2018–2023 news): https://huggingface.co/datasets/simon-mellergaard/FNSPID_reduced (original: https://github.com/Zdong104/FNSPID_Financial_News_Dataset)"),
  B("Yahoo Finance prices and macro series via the yfinance library: https://pypi.org/project/yfinance/ and https://finance.yahoo.com"),
  B("Alpaca Market Data News API: https://docs.alpaca.markets/docs/news-api"),
  B("Pretrained headline classifier: https://huggingface.co/hatmimoha/finance-article-titles-classifier"),
  B("Processed CSV copies of every dataset in this project: https://github.com/kaamilstudiesig/Range-Predictor/tree/main/data/csv"),
  H2("5.3 Reason for Selecting the Datasets"),
  P("FNSPID was chosen because it is one of the largest free datasets that links news headlines to specific stock tickers with dates, which is exactly what is needed to study “news → price” effects. Yahoo Finance gives free, adjusted daily prices without an API key, and the same source provides the macro series, so all numbers share the same trading calendar. Alpaca news was added because FNSPID stops in 2023; it allows the findings to be tested on a completely unseen period in 2026."),
  P("The 30 companies were not hand-picked. A candidate list of about four companies per sector (45 in total) was ranked by how many headlines each had **and** by how even their coverage was across years, and the best-covered companies in each sector were kept. This keeps all 11 sectors represented while ensuring enough news for analysis."),
  H2("5.4 Number of Rows and Columns"),
  P(`The row and column counts of each dataset are listed in **${t51.id}**. The largest analysis table is the engineered feature table with 65,850 ticker-days and 51 columns (date, ticker, 46 features, target date and two targets).`),
  H2("5.5 Description of Each Attribute"),
  P(`The attributes of the price and macro data are described in **${t52.id}**, the news attributes in **${t53.id}**, and the engineered features in **${t54.id}**.`),
  ...t52.blocks, ...t53.blocks, ...t54.blocks,
  H2("5.6 Data Types"),
  P("The data contains all the main types studied in the course: **numerical continuous** (prices, returns, macro levels, sentiment score, confidence), **numerical discrete** (volume, headline counts), **categorical nominal** (ticker, sector, news category, raw label, source), **ordinal** (sentiment −1/0/+1, day of week), **datetime** (trading date and UTC publication timestamp) and **free text** (headline title)."),
  H2("5.7 Time Period Covered"),
  P("Prices and macro data cover 2 January 2018 to 4 December 2026 (2,244 trading days). FNSPID headlines cover 1 January 2018 to 31 December 2023. Alpaca headlines cover 29 April 2026 to 30 November 2026. There is therefore a news gap from January 2024 to April 2026, during which only price and macro data exist."),
  H2("5.8 Data Collection Methodology"),
  B("**News:** the FNSPID CSV was downloaded once and read in chunks of 200,000 rows; only rows for the 45 candidate tickers were kept. Alpaca headlines were fetched by ticker through the REST API."),
  B("**Prices and macro:** yfinance downloads daily bars from 2018. A GitHub Actions job runs every weekday after the US market close and appends only new days (incremental update), so the dataset stays current."),
  B("**Labels:** a large language model (Qwen2.5-3B-Instruct on Kaggle GPUs) labelled about 9,700 headlines with topic and sentiment probabilities. A FinBERT model was trained to copy these probabilities (knowledge distillation) and reached 80.0% agreement with the teacher on 1,456 held-out headlines (macro-F1 0.638). For the full archive, a pretrained finance headline classifier running on a normal CPU was used, and its 61 labels were mapped onto the project’s 8 categories."),
  H2("5.9 Dataset Limitations and Reliability"),
  B("**Coverage:** only 92,632 of 154,982 headlines (59.8%) received a usable label, and 44.7% of labelled headlines fall into “other” (market roundups, stock lists), which carry little company-specific information."),
  B("**Timing:** many FNSPID timestamps are dates without a time of day. A headline dated day D may have been published after that day’s close, which can make news look slightly more useful than it really is."),
  B("**Selection bias:** the universe consists of companies that are large and well covered today, so failed or delisted companies are absent (survivorship bias)."),
  B("**News gap:** no headlines exist between 2024 and April 2026, and the Alpaca source differs in style from FNSPID."),
  B("**Reliability:** prices come from a widely used public source and passed all validity checks in Chapter 7 (no missing values, no duplicates, no high < low). Labels are machine-generated and imperfect, so news results should be read as indicative."),
);

// 6. Tools
const t61 = table(6, "Tools and technologies used and their purpose", ["Tool / Library", "Purpose in this project"], [
  ["Python 3.12", "Main programming language for data collection, cleaning, analysis and modelling"],
  ["Jupyter Notebook", "Interactive EDA notebook (analysis/eda.ipynb) with code, charts and written findings"],
  ["Kaggle Notebooks (GPU)", "Running the Qwen2.5 teacher and training the FinBERT student on free GPUs"],
  ["pandas, NumPy, PyArrow", "Loading, cleaning, merging and reshaping tables; Parquet file storage"],
  ["Matplotlib", "All static charts: histograms, box plots, bar charts, line charts, scatter plots, heatmaps, pie chart"],
  ["SciPy", "Fitting the normal distribution and t-distribution confidence intervals in the event study"],
  ["scikit-learn", "Mutual information ranking of features and evaluation metrics (accuracy, AUC)"],
  ["XGBoost", "Gradient-boosted decision trees for the next-day direction model"],
  ["Hugging Face Transformers, PyTorch", "FinBERT, Qwen2.5 and the pretrained headline classifier for news labelling"],
  ["yfinance, Alpaca API", "Downloading prices, macro series and recent news"],
  ["FastAPI", "Backend web API that serves data, predictions and replays to the dashboard"],
  ["Next.js, React, shadcn/ui", "Interactive web dashboard (range-predictor.vercel.app)"],
  ["GitHub, GitHub Actions, Vercel", "Version control, daily automated data refresh and retraining, website hosting"],
  ["TradingView Pine Script", "Exporting the trained model as a chart indicator traders can view"],
], [3000, 6026]);
add(H1("6. Tools and Technologies Used"),
  P(`The project used a Python data science stack for the analysis and a small web stack to present the results. ${t61.id} lists each tool and the reason it was used.`),
  ...t61.blocks,
  P("**Jupyter Notebook** was the main environment for exploration because each analysis step can be run, inspected and explained next to its chart. **Kaggle notebooks** were used only for the GPU-heavy language model work, because labelling thousands of headlines with a 3-billion-parameter model is not practical on a laptop. **Parquet** files were used instead of CSV for speed and to preserve data types (for example, UTC timestamps), while CSV copies are exported for easy viewing in Excel."),
);

// 7. Preprocessing
const t71 = table(7, "Dataset before and after cleaning and preparation", ["Item", "Before", "After", "Action taken"], [
  ["Price table", "100,924 rows, 45 tickers", "69,564 rows, 30 tickers + SPY", "Kept only the selected universe"],
  ["Feature rows", "67,320 ticker-days", "65,850 ticker-days", "Dropped first 49 sessions per ticker (moving-average warm-up)"],
  ["Missing values in features", "News counts empty on no-news days; warm-up NaN", "0", "News counts filled with 0; warm-up rows dropped; ±inf → NaN"],
  ["Alpaca timestamp type", "string (“2026-04-29T10:31:22Z”)", "datetime64 UTC", "Converted with pd.to_datetime(utc=True)"],
  ["Headline texts to label", "154,982 rows", "111,227 unique texts", "Labelled each unique title once, then joined back"],
  ["Headlines with usable label", "154,982", "92,632 (59.8%)", "Unmapped classifier labels excluded"],
  ["Weekend/holiday headlines", "Dated on non-trading days", "Moved to next trading day", "assign_trading_day()"],
  ["Macro calendar", "Futures/FX trade on other days", "2,244 NYSE days", "Re-indexed to NYSE days and forward-filled"],
  ["Negative oil price (−37.63)", "1 row, 20 Apr 2020", "Kept", "Real event; use dollar change, not % change"],
], [2100, 2300, 2100, 2526]);
const t72 = table(7, "Sample rows before (raw headline) and after (labelled)", ["Ticker", "Headline (raw)", "Category", "Sentiment", "Confidence"], [
  ["CVX", "5 Dividend Growth Stocks With Upside To Analyst Targets", "analyst", "+1", "0.83"],
  ["GE", "Dow Movers: INTC, IBM", "other", "0", "0.90"],
  ["INTC", "Intel Launches Core Ultra Series 3 Processors in the Philippines", "product_market", "+1", "1.00"],
  ["INTC", "Intel Boosts Margins Through Strategic Yield Salvage", "macro_sector", "0", "0.94"],
], [900, 4326, 1500, 1100, 1200]);
add(H1("7. Data Preprocessing and Preparation"),
  P("Before any analysis, the raw files were checked and transformed so that every row represents information that was really available at the close of each trading day. The main steps are described below and summarised in " + `**${t71.id}**.`),
  H2("7.1 Checking Missing Values"),
  ...shot(7, "code_01_quality_checks.png", "Data quality checks on the news, price and macro datasets",
    "The first check counted missing values, duplicates and invalid values in the three stored datasets ({fig}). All three tables have zero missing values after download, because rows without a closing price are removed during collection (dropna on close)."),
  P("Missing values do appear later, by design, when features are built: rolling indicators such as the 50-day moving average are undefined for the first 49 sessions of each stock, and companies with no headline on a given day have no news counts. The first case was handled by dropping these warm-up rows; the second by filling counts and sentiment sums with 0, since “no news” is meaningful information, not unknown data."),
  H2("7.2 Removing Duplicate Records"),
  P("FNSPID often lists the same headline several times for the same company and day (for example, syndicated by different publishers). Duplicates were removed using the key (ticker, UTC date, stripped title). After cleaning, the check in Figure 7.1 confirms zero duplicate headlines and zero duplicate (date, ticker) price rows. Across companies, the same headline text still appears for several tickers, so the 154,982 rows contain only 111,227 unique texts; each text was labelled once to save computation and then joined back."),
  H2("7.3 Handling Inconsistent Entries"),
  B("**Whitespace and very short titles:** titles were stripped of extra spaces, and titles of 8 characters or fewer were removed as non-informative."),
  B("**Calendars:** news is published on weekends and holidays, and macro futures trade on days the stock market is closed. All series were aligned to the New York Stock Exchange calendar: weekend headlines were rolled forward to the next trading session, and macro series were forward-filled onto trading days."),
  B("**Label mapping:** the pretrained classifier produces 61 labels such as BULLISH_EARNINGS_BEAT_EXPECTATIONS_NEWS. These were mapped consistently onto 8 categories, with the prefix (BULLISH / BEARISH / UNRATED) giving the sentiment."),
  ...shot(7, "code_03_alignment.png", "Aligning headline timestamps and macro data to trading days",
    "The alignment code is shown in {fig}."),
  H2("7.4 Correcting Data Types"),
  ...shot(7, "code_02_dtypes.png", "Converting Alpaca timestamps from text to UTC datetime",
    "The Alpaca API returns timestamps as text. These were converted to timezone-aware UTC datetimes so that they can be compared and grouped with FNSPID timestamps ({fig}). Prices and volumes were stored as floats, tickers and titles as strings, and sentiment as integers."),
  H2("7.5 Handling Outliers"),
  P("Stock returns contain genuine extreme values. Using the 1.5 × IQR rule, 6.6% of daily returns fall outside the range −3.80% to +3.95% (see Figure 8.3). The largest moves, such as Occidental Petroleum’s −52.0% on 9 March 2020 during the oil price war, are real market events, not errors. Removing them would hide exactly the risk the project wants to study, so they were **kept**. Instead, robust choices were made: tree-based models (XGBoost) that are insensitive to extreme values, median-based sector summaries, and log-scale or clipped axes in charts."),
  H2("7.6 Detecting Invalid Values"),
  P("Validity rules were checked on the price table: no closing price is zero or negative, no day has a high lower than its low, and no volume is zero (Figure 7.1). One apparently invalid value was found: WTI crude oil closed at **−37.63 USD** on 20 April 2020. This is historically correct (futures holders paid buyers to take delivery during the COVID-19 demand collapse), so it was kept, and oil was measured as a dollar change for correlations, because a percentage change across a negative price is meaningless. Infinite values created by divisions were replaced by missing values before modelling."),
  H2("7.7 Feature Engineering and Leakage Control"),
  ...shot(7, "code_04_features.png", "Building the final feature table",
    "The cleaned data was turned into one row per company per trading day ({fig}). The target for row D is whether the close on the next trading day is higher than the close on day D. The code asserts that every target date is strictly after its feature date, which guarantees that no future information leaks into the inputs. The final table has 65,850 rows, 46 features and no missing values."),
  H2("7.8 Before and After Summary"),
  P(`The effect of each cleaning step is summarised in **${t71.id}**, and **${t72.id}** shows sample rows before labelling (raw headline only) and after labelling (with category, sentiment and confidence).`),
  ...t71.blocks, ...t72.blocks,
);

// 8. EDA
const t81 = table(8, "Descriptive statistics of daily stock returns (30 stocks, 2018–2026)", ["Statistic", "Value", "Statistic", "Value"], [
  ["Count", "67,290", "Standard deviation", "2.23%"],
  ["Mean", "+0.078%", "Minimum", "−52.01% (OXY, 9 Mar 2020)"],
  ["Median", "+0.074%", "Maximum", "+33.70% (OXY, 5 Jun 2020)"],
  ["Mode (0.1% bins)", "−0.1%", "Skewness", "0.11"],
  ["First quartile (Q1)", "−0.89%", "Excess kurtosis", "17.36"],
  ["Third quartile (Q3)", "+1.04%", "Outside 1.5 × IQR", "6.6%"],
], [2300, 2213, 2300, 2213]);
const t82 = table(8, "Statistical summary of the main numerical variables", ["Variable", "Count", "Mean", "Std", "Min", "Median", "Max"], [
  ["Daily return (%)", "67,290", "0.08", "2.23", "−52.01", "0.07", "33.70"],
  ["Volume (millions)", "67,320", "35.4", "87.3", "0.46", "9.48", "2,511.5"],
  ["VIX (points)", "2,244", "19.64", "7.17", "9.15", "17.84", "82.69"],
  ["10-year yield (%)", "2,244", "3.02", "1.31", "0.50", "3.08", "5.31"],
  ["WTI oil (USD)", "2,244", "69.52", "17.51", "−37.63", "69.26", "123.70"],
  ["Gold (USD)", "2,244", "2,238.5", "996.9", "1,176.2", "1,870.5", "5,318.4"],
], [2126, 1100, 1100, 1100, 1200, 1200, 1200]);
const t83 = table(8, "Walk-forward directional accuracy, January 2021 – December 2023 (22,590 predictions per model)", ["Model / baseline", "Accuracy", "AUC"], [
  ["Random guess", "50.00%", "0.500"],
  ["Momentum (yesterday’s direction repeats)", "51.06%", "–"],
  ["XGBoost, price + macro features", "50.96%", "0.516"],
  ["Always predict “up”", "51.33%", "–"],
  ["XGBoost, price + macro + news features", "51.35%", "0.524"],
], [5026, 2000, 2000]);

add(H1("8. Exploratory Data Analysis (EDA), Data Visualisation and Interpretation"),
  P("This chapter answers the objectives in Chapter 4 through univariate, bivariate and multivariate analysis, followed by a statistical summary and a predictive check. Every chart was produced in the project notebook (analysis/eda.ipynb) or the accompanying analysis scripts, and every number quoted is computed from the data. A consistent, colour-blind-safe palette is used, with green for up/positive and red-orange for down/negative."),
  H2("8.1 Univariate Analysis"),
  P("Univariate analysis looks at one variable at a time: how the companies and headlines are distributed, how daily returns behave, and how news topics and sentiment are spread."),
  ...viz(8, "01_universe.png", "Tickers per sector and headlines per company",
    "Number of tickers in each sector (left) and number of headlines per company (right)",
    "Horizontal bar charts are the clearest way to compare counts across many named categories, and sorting the bars makes the ranking easy to read.",
    "Information Technology has the most companies (5). Headline counts are very uneven: Apple has the most (8,669), followed by NVIDIA, Disney, Intel and Microsoft, while Southern Co. (1,080) and Newmont (1,448) have the fewest.",
    "Media attention is concentrated on large technology and consumer brands; utilities, real estate and materials companies receive five to eight times less coverage.",
    "Any news-based signal will be strongest for heavily covered companies, and conclusions for lightly covered sectors rest on far fewer headlines."),
  ...viz(8, "02_monthly_news.png", "Monthly headline volume by sector",
    "Monthly number of headlines, stacked by sector (2018–2023)",
    "A stacked area chart shows both the total over time and each sector’s contribution in a single view.",
    "Headline volume is fairly flat at 13,000–19,000 a year in 2018–2021, then jumps to 35,366 in 2022 and 54,595 in 2023, peaking in October 2023 at 5,831 headlines. Industrials receive the most coverage in 2018–2020 and Information Technology from 2022 onwards.",
    "The dataset becomes denser in later years, so news features carry more information in 2022–2023 than in 2018.",
    "Models trained on early years see less news than models used later; time-aware (walk-forward) testing is needed rather than random splits."),
  ...shot(8, "code_05_univariate.png", "Implementation: descriptive statistics of daily returns",
    "The descriptive statistics of daily returns were computed as shown in {fig}; the results are collected in " + `**${t81.id}**.`),
  ...t81.blocks,
  P("The mean and median daily return are almost identical (about +0.08%), and the skewness is close to zero, so returns are roughly symmetric. However, the excess kurtosis of 17.4 is far above the value of 0 expected for a normal distribution, meaning extreme days are much more common than a bell curve would suggest."),
  ...viz(8, "04_return_tails.png", "Distribution of daily returns against a normal curve",
    "Histogram of all ticker-day returns with a fitted normal curve (log scale)",
    "A histogram is the standard way to show the distribution of a single numerical variable. A log-scale y-axis makes the rare extreme values visible, and the overlaid normal curve gives a reference.",
    "The centre of the histogram is taller and narrower than the normal curve, and both tails extend much further. 1.74% of returns lie beyond three standard deviations, compared with 0.27% under the normal fit, which is 6.4 times as often.",
    "Stock returns are “fat-tailed”: most days are quiet, but crashes and spikes happen far more often than standard statistics assume.",
    "Risk measures and models that assume normality underestimate real risk. This is why outliers were kept and why tree-based models were preferred."),
  ...viz(8, "09_up_day_base_rates.png", "Share of up days for each company",
    "Percentage of sessions on which each stock closed higher",
    "A dot plot with a 50% reference line makes it easy to see which companies are above or below a coin flip.",
    "26 of the 30 companies rise on at least half of their sessions. The range is narrow, from 49.0% (Boeing) to 54.4% (Visa).",
    "Over 2018–2026 stocks went up slightly more often than down, so “always predict up” is already right about 51–52% of the time.",
    "Any model must beat this base rate, not 50%, to show real skill. This baseline is used in Section 8.5."),
  ...shot(8, "code_06_categorical.png", "Implementation: frequency of news categories and sentiment",
    "Frequencies of the two categorical news variables were computed as in {fig}."),
  ...viz(8, "11_category_and_sentiment.png", "News categories and sentiment within each category",
    "Number of labelled headlines per category (left) and sentiment share within each category (right)",
    "A bar chart shows category frequencies; a dot plot compares three percentages per category without the clutter of stacked bars.",
    "“Other” is the most frequent category (44.7%), followed by analyst (29,051 headlines). Analyst headlines are 85.5% positive, product/market headlines are also mostly positive, while operations and regulatory/legal headlines have the largest negative shares.",
    "Much financial news is generic market commentary, and analyst headlines are overwhelmingly positive (upgrades and price targets are publicised more than downgrades). Bad news is concentrated in operations (recalls, strikes) and legal topics.",
    "Raw sentiment alone is biased towards positive; the topic of a headline adds context that sentiment misses."),
  ...viz(8, "15_sentiment_pie.png", "Overall sentiment of headlines",
    "Share of positive, neutral and negative headlines",
    "A pie chart is suitable here because there are only three parts of one whole.",
    "Half of the headlines are neutral (50.0%), 43.6% are positive and only 6.5% are negative.",
    "Positive and neutral headlines outnumber negative ones by about 14 to 1.",
    "Negative news is rare, so each negative headline may be more informative than a positive one; this is tested in the event study (Section 8.2).", 3.6),

  H2("8.2 Bivariate Analysis"),
  P("Bivariate analysis studies the relationship between two variables at a time, for example sector and return, news count and next-day move, or VIX level and volatility."),
  ...viz(8, "03_sector_prices.png", "Price growth by sector since 2018",
    "Median indexed closing price by sector (first observation = 100)",
    "A line graph is the natural choice for a variable over time, and indexing all stocks to 100 allows sectors with very different share prices to be compared.",
    "All sectors fall sharply in March 2020. Information Technology then pulls far ahead and ends at 885 (about 8.9 times its 2018 level), while sectors such as utilities, real estate and consumer staples grow slowly.",
    "Long-run returns differ hugely between sectors, driven mainly by the technology boom.",
    "Sector membership strongly affects long-term growth, which motivates including sector-relative and market-relative features."),
  ...viz(8, "14_sector_boxplot.png", "Daily return spread by sector",
    "Box plots of daily returns for each sector (clipped to ±15% for display)",
    "Box plots compare the median, spread and outliers of a numerical variable across categories in one compact chart.",
    "Medians are all close to zero. Consumer Staples (std 1.36%) and Utilities (1.49%) have the narrowest boxes, while Information Technology and Consumer Discretionary (both 2.87%) and Energy (2.44%) have the widest spreads and most outliers.",
    "High-growth sectors are also the riskiest day to day; defensive sectors move less.",
    "Growth and risk go together. A next-day model sees more noise in technology and energy stocks than in staples and utilities."),
  ...viz(8, "05_volatility.png", "Market volatility and the VIX over time",
    "SPY 20-day realised volatility (annualised) with the VIX index",
    "Overlaying two time series on the same axis shows whether they rise and fall together.",
    "The two lines track each other closely. Realised volatility peaks at 93.2% on 27 March 2020 (COVID-19 crash), with smaller peaks in 2022 (35%) and 2025 (54%).",
    "The market alternates between calm and stressful “regimes”, and the VIX captures these regimes in real time.",
    "Volatility clusters in time, so VIX and recent volatility are useful features for predicting the size of the next move, even if not its direction."),
  ...viz(8, "08_price_vs_return.png", "Why predict direction, not price",
    "Closing price today vs tomorrow (left) and daily return today vs tomorrow (right)",
    "Scatter plots with fitted lines are the standard tool for showing the strength of a relationship between two numerical variables.",
    "Today’s price explains tomorrow’s price almost perfectly (R² = 0.9992), but today’s return explains almost none of tomorrow’s return (R² = 0.0017).",
    "The near-perfect price fit is an illusion: tomorrow’s price is simply close to today’s. The real question, which way it moves, has almost no linear pattern.",
    "Predicting the price level is meaningless for decisions; predicting the direction of the change is the honest problem, and it is a hard one."),
  ...viz(8, "10_news_and_moves.png", "Do days with news move more?",
    "Average absolute next-day return by number of headlines per company-day",
    "A bar chart compares a single average across ordered groups (0, 1, 2–4, 5–9, 10+ headlines).",
    "The average next-day move is 1.47% on days with headlines and 1.29% on days without, across 38,406 company-days, and it rises with the number of headlines.",
    "News is associated with bigger price moves: more attention means more trading and larger reactions.",
    "News helps predict how much a stock will move (volatility) more than which way it will move."),
  ...shot(8, "code_08_bivariate.png", "Implementation: next-day move and up-rate by VIX level",
    "The relationship between the VIX and the next-day move was computed by grouping days into VIX bands ({fig})."),
  ...viz(8, "18_vix_regime.png", "Next-day move size by VIX level",
    "Mean absolute next-day return for each VIX band",
    "A bar chart compares a summary statistic across ordered categories, which shows a trend clearly.",
    "The average next-day move rises steadily from 1.08% when VIX is below 15 to 2.83% when VIX is above 30, about 2.6 times larger. The share of up days stays between 50% and 54% in every band.",
    "Fear (VIX) predicts the size of moves very well but says little about their direction.",
    "This is one of the strongest relationships in the data and is useful for risk management, for example reducing position sizes when the VIX is high."),
  ...viz(8, "16_weekday.png", "Day-of-week (seasonal) pattern",
    "Share of up sessions (left) and mean return (right) by weekday of the predicted day",
    "Bar charts compare a small number of categories directly, which suits a check for weekly seasonality.",
    "Mondays (52.7%) and Fridays (52.8%) have the highest shares of up days; Tuesdays (51.2%) the lowest. Mean returns fall from +0.12% on Monday to +0.04% on Thursday.",
    "There is a mild weekly pattern, but the differences are small (about 1.5 percentage points) compared with daily noise.",
    "Day of week was included as a feature, but it is not a reliable trading rule on its own."),
  ...viz(8, "12_event_study.png", "Event study: price path around headlines",
    "Mean cumulative return from 2 days before to 5 days after a headline, by sentiment (left) and category (right), with 95% confidence bands",
    "An event study line chart is the standard method in finance for showing how prices behave around an event, and the shaded bands show how certain each average is.",
    "After negative headlines, prices dip to about −0.25% on the headline day and recover to roughly +0.04% by day +5. Positive and neutral headlines follow almost the same gently rising path (+0.42% and +0.45% at day +5). By category, regulatory/legal (+0.84%) and earnings (+0.82%) news are followed by the largest gains, but their confidence bands are wide and overlap.",
    "Negative news has a visible short-term effect that fades within a week; positive news is not distinguishable from normal market drift. Most category differences are not statistically clear.",
    "News effects are real but small and short-lived. The negative-news dip is the clearest effect, consistent with markets reacting quickly to bad news."),

  H2("8.3 Multivariate Analysis"),
  P("Multivariate analysis looks at many variables together to find groups that move together and to rank which inputs matter most for the next-day outcome."),
  ...viz(8, "06_macro_correlation.png", "Correlation heatmap of daily macro changes",
    "Pearson correlation of daily changes in SPY, VIX, 10-year yield, oil, dollar index and gold",
    "A correlation heatmap summarises all pairwise relationships among several variables in one chart, with colour showing strength and sign.",
    "The strongest relationship is between SPY and VIX (r = −0.79): when stocks fall, fear rises. Other pairs are weak to moderate: the dollar and gold move in opposite directions (r = −0.38), and the dollar rises with bond yields (r = +0.31).",
    "The VIX is close to a mirror image of the market, while rates, oil, the dollar and gold carry more independent information.",
    "Using all six macro series adds diversity, but VIX and SPY overlap heavily."),
  ...viz(8, "07_spy_tnx.png", "Stability of the stock–bond relationship",
    "Rolling 60-day correlation between SPY and the 10-year Treasury yield",
    "A rolling-correlation line chart shows whether a relationship is stable or changes over time, which a single heatmap cannot show.",
    "The correlation swings from −0.70 to +0.64, changing sign several times, especially around the 2022 inflation and rate-hike period.",
    "Relationships between assets are not fixed; they depend on the economic regime.",
    "Models must be retrained regularly (the project retrains monthly), because a pattern learned in one regime can reverse in the next."),
  ...shot(8, "code_07_heatmap.png", "Implementation: feature correlation with the next-day return",
    "The correlation of the engineered features with each other and with the next-day return was computed as in {fig}."),
  ...viz(8, "17_feature_heatmap.png", "Feature correlation heatmap",
    "Correlation between price, macro and news features and the next-day return (ret_next)",
    "A heatmap is the most compact way to inspect correlations among 14 variables at once.",
    "Momentum features are strongly correlated with one another (20-day return vs distance from 20-day average r = 0.85; RSI vs distance from average r = 0.83; 20-day return vs MACD r = 0.82). Volatility, daily range and VIX form a second cluster (0.49–0.65). The bottom row is almost white: no feature has a correlation above 0.08 in size with the next-day return; the largest is the market’s own previous-day return (−0.073).",
    "Many technical indicators measure the same thing, and none has a meaningful straight-line relationship with tomorrow’s return. The small negative value for spy_ret_1 suggests slight next-day reversal after big market days.",
    "Linear relationships are almost absent, so any useful signal must come from non-linear combinations, which is why a tree-based model was used."),
  ...viz(8, "13_feature_rankings.png", "Ranking of features by correlation and mutual information",
    "Top features by absolute Pearson correlation (left) and by mutual information (right) with next-day return",
    "Ranked lollipop and bar charts compare many features on one measure; mutual information also captures non-linear dependence that correlation misses.",
    "The previous day’s market return has the largest linear correlation (r = −0.073). Mutual information ranks 20-day volatility first (0.0785 nats), followed by other volatility and macro features. News features rank low on both measures.",
    "Volatility features carry the most information about the next-day return, mostly about its size, while news features add little on average.",
    "The factors that most influence the outcome are market-wide conditions and recent volatility, not company headlines."),

  H2("8.4 Statistical Summary"),
  P(`The descriptive statistics of the main numerical variables are given in **${t82.id}**; the return statistics were produced by the implementation in Figure 8.3.`),
  ...t82.blocks,
  P("**Insights from the statistics:**"),
  B("**Returns:** a tiny positive average (+0.08% a day, roughly 20% a year) hidden inside large daily noise (standard deviation 2.23%), i.e. the noise is about 29 times larger than the average drift. This is why next-day prediction is so hard."),
  B("**Volume:** the mean (35.4 million) is almost four times the median (9.5 million), showing a strongly right-skewed distribution driven by a few very heavily traded stocks such as Tesla, NVIDIA and Apple."),
  B("**VIX:** usually between 15 and 22, but with a maximum of 82.7 in March 2020; its mean (19.6) is above its median (17.8) because of rare panic spikes."),
  B("**10-year yield:** ranges from 0.50% (2020) to 5.31% (2023), reflecting the shift from near-zero rates to the fastest rate-hiking cycle in decades."),
  B("**Oil and gold:** oil includes the historic negative price; gold more than quadrupled from its minimum to 5,318 USD, a sign of strong demand for safe-haven assets in recent years."),

  H2("8.5 Predictive Validation of the Insights"),
  P(`To check whether the patterns found above can actually predict direction, an XGBoost model was trained with **walk-forward validation**: it was retrained every 21 trading days using only past data, and tested on the following month from January 2021 to December 2023. The results are shown in **${t83.id}**, and the comparison with baselines is drawn in Figure 8.23.`),
  ...t83.blocks,
  ...viz(8, "19_model_vs_baseline.png", "Model accuracy against simple baselines",
    "Directional accuracy of the two XGBoost models and three baselines",
    "A horizontal bar chart with a zoomed axis makes small differences between models visible while labelling exact values.",
    "All approaches lie between 50.96% and 51.35%. The price + news model is the best by a tiny margin, just 0.02 points above always predicting “up”. By company, accuracy ranges from 48.3% (Newmont) to 54.3% (NVIDIA).",
    "On average, neither price, macro nor news features give a meaningful edge over the simplest baseline.",
    "This supports the weak form of the Efficient Market Hypothesis for large, liquid US stocks at a one-day horizon."),
  ...viz(8, "20_confident_calls.png", "Accuracy of high-confidence calls only",
    "Hit rate when the model only acts on its most confident predictions, 2023 test year vs 2026 unseen period",
    "A bar chart with a baseline line compares the hit rates of four scenarios directly and shows how many trades each is based on.",
    "In 2023, the price + news model’s confident calls were right 67.9% of the time (302 calls on 23 days, Sharpe ratio 1.43 after 10 basis-point trading costs). In the unseen 2026 period with Alpaca news, the hit rate fell to 48.9% (45 calls on only 6 days), although the few winning calls were large.",
    "There may be a small edge when the model is very confident and news is present, but it rests on very few trading days and is not statistically significant (t-statistic about 1.4).",
    "The result is promising but unproven. A longer live test is needed before the strategy could be trusted, which is why the project keeps scoring its predictions every day."),
);

// 9. SDG
add(H1("9. SDG (Sustainable Development Goal) Report"),
  P("The United Nations adopted 17 Sustainable Development Goals (SDGs) in 2015 as a shared plan to reduce poverty and inequality and to build sustainable economies by 2030. Each goal has specific targets. A data exploration project on stock markets does not build roads or clean water, but it can contribute to goals that concern how people save, invest and make economic decisions. This project mainly addresses **SDG 8** and also supports **SDG 4** and **SDG 10**."),
  H2("9.1 SDG 8: Decent Work and Economic Growth"),
  P("SDG 8 aims to promote sustained, inclusive economic growth and productive employment. **Target 8.10** asks countries to strengthen the capacity of financial institutions and to expand access to financial services for all. Access alone is not enough: when new investors enter the market without understanding risk, they can lose their savings, which works against inclusive growth."),
  P("Our analysis contributes by showing, with real data, what ordinary investors face. Daily stock moves are mostly noise (the noise is about 29 times the average daily gain), extreme days happen six times more often than textbook models assume, and even a carefully built machine-learning model is right only about 51% of the time. These findings, shown through simple charts on a public dashboard, can help new investors set realistic expectations, prefer long-term diversified investing over daily speculation, and avoid paying for tools that promise guaranteed predictions."),
  H2("9.2 SDG 4: Quality Education (Target 4.4)"),
  P("Target 4.4 aims to increase the number of young people with relevant skills, including technical and financial skills, for employment and entrepreneurship. The project itself is a learning resource: the notebook, the website guide and the open-source code explain step by step how to collect financial data, clean it, avoid look-ahead mistakes and judge a model against baselines. Students can reuse this workflow to build their own data literacy and financial literacy."),
  H2("9.3 SDG 10: Reduced Inequalities"),
  P("Large institutions have paid data feeds, analysts and research teams, while small investors depend on headlines and social media. This information gap is a form of inequality. By using only free public data and publishing the results openly, the project shows what can be learned from news without expensive tools and makes the evidence available to anyone. It also shows that a confident claim of high accuracy should be checked against a simple baseline, a skill that protects people with fewer resources from misleading financial advice."),
  H2("9.4 Our Understanding and Contribution"),
  P("We understand the SDGs not only as environmental goals but as a framework for fair and stable economic participation. Our contribution is modest and specific: transparent evidence about market predictability, open educational material, and a tool that reports its own failures as clearly as its successes. We believe that honest analysis of financial data supports sustainable growth, because savings that are protected from avoidable losses can be invested productively over the long term."),
);

// 10. Conclusion
add(H1("10. Conclusion"),
  H2("10.1 Significant Trends, Relationships and Anomalies"),
  B("**Trends:** news coverage stayed at 13,000–19,000 headlines a year until 2021, then jumped to 54,595 in 2023, peaking at 5,831 in October 2023; Information Technology stocks grew about 8.9 times over the period and dominated both returns and media attention."),
  B("**Strong relationships:** SPY and VIX (r = −0.79); momentum indicators with each other (r up to 0.85); VIX level with the size of next-day moves (1.08% below 15 vs 2.83% above 30); headline count with the size of the next move (1.47% vs 1.29%)."),
  B("**Weak relationships:** no single feature has a correlation above 0.08 in size with the next-day return, and today’s return explains only 0.17% of tomorrow’s."),
  B("**Unusual patterns and anomalies:** negative oil price (−37.63 USD, April 2020); Occidental Petroleum’s −52% day; SPY volatility of 93% in March 2020; the stock–bond correlation changing sign several times."),
  B("**Highest and lowest categories:** Apple has the most headlines and Southern Co. the fewest; “other” and analyst are the most common news topics and regulatory/legal the rarest; Information Technology and Consumer Discretionary are the most volatile sectors and Consumer Staples the least; Visa has the highest up-day rate (54.4%) and Boeing the lowest (49.0%)."),
  B("**Seasonal patterns:** a mild day-of-week effect, with Mondays and Fridays rising slightly more often (about 52.7%) than Tuesdays (51.2%)."),
  B("**Unexpected discoveries:** analyst headlines are 85.5% positive; positive news is not followed by better returns than neutral news; and the impressive-looking price prediction (R² = 0.9992) is meaningless."),
  H2("10.2 Learnings, Key Insights and Real-World Usefulness"),
  P("The most important learning is that **visualising the data before modelling prevents false conclusions**. The fat-tailed return histogram, the price-vs-return scatter plots and the up-day base rates together show why naïve accuracy claims are misleading. The second learning is that news matters more for **how much** a stock moves than for **which way**: news days and high-VIX days are followed by larger moves, while direction remains close to a coin flip. The third is that negative news has a short-lived effect that fades within about a week."),
  P("These findings are useful in practice: risk managers can use news volume and VIX to anticipate volatile days; investors can see why daily trading on headlines is unlikely to beat a simple buy-and-hold approach; and anyone evaluating an “AI stock predictor” can apply the same test used here, which is to compare it with “always up” on unseen data."),
  H2("10.3 Limitations"),
  B("News labels come from automated classifiers; 40% of headlines could not be labelled and 45% of labelled ones are generic “other”."),
  B("FNSPID headlines often lack an exact time, so some headlines may have been published after the close of the day they are dated."),
  B("There is no news between January 2024 and April 2026, and the 2026 test period is short (146 trading days)."),
  B("The 30 companies are large US stocks chosen for good coverage today, which introduces survivorship bias and may not generalise to small or Indian companies."),
  B("Only headlines were used, not full article text, social media or options data; and only one-day horizons were modelled in detail."),
  H2("10.4 Future Scope"),
  B("Use exact publication times and intraday prices to measure reactions within minutes instead of days."),
  B("Label all headlines with the distilled FinBERT model on GPU and extend coverage to full article text and social media."),
  B("Extend the analysis to Indian markets (NIFTY 50 data has already been collected) and to longer horizons such as 5 and 20 days."),
  B("Continue the live daily loop for a full year to obtain a statistically meaningful out-of-sample test of the high-confidence strategy."),
  B("Predict volatility (the size of the move) directly, since the analysis shows this is far more predictable than direction."),
);

// 11. References
add(H1("11. References"),
  H2("11.1 Dataset Source Links"),
  N("FNSPID reduced dataset (2018–2023 news): https://huggingface.co/datasets/simon-mellergaard/FNSPID_reduced", "refs"),
  N("Dong, Z., Fan, X. and Peng, Z. (2024). FNSPID: A Comprehensive Financial News Dataset in Time Series. Proceedings of KDD 2024. https://arxiv.org/abs/2402.06698 ; https://github.com/Zdong104/FNSPID_Financial_News_Dataset", "refs"),
  N("Yahoo Finance via the yfinance Python library: https://pypi.org/project/yfinance/", "refs"),
  N("Alpaca Market Data, News API documentation: https://docs.alpaca.markets/docs/news-api", "refs"),
  H2("11.2 GitHub Code Link and Project Website"),
  N("Project source code: https://github.com/kaamilstudiesig/Range-Predictor", "refs"),
  N("EDA notebook: https://github.com/kaamilstudiesig/Range-Predictor/blob/main/analysis/eda.ipynb", "refs"),
  N("Live dashboard: https://range-predictor.vercel.app", "refs"),
  H2("11.3 Other References"),
  N("Fama, E. F. (1970). Efficient Capital Markets: A Review of Theory and Empirical Work. The Journal of Finance, 25(2), 383–417.", "refs"),
  N("Chen, T. and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. Proceedings of KDD 2016. https://arxiv.org/abs/1603.02754", "refs"),
  N("Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models. https://arxiv.org/abs/1908.10063", "refs"),
  N("Hinton, G., Vinyals, O. and Dean, J. (2015). Distilling the Knowledge in a Neural Network. https://arxiv.org/abs/1503.02531", "refs"),
  N("Qwen Team (2024). Qwen2.5 Technical Report. https://arxiv.org/abs/2412.15115", "refs"),
  N("hatmimoha, finance-article-titles-classifier (Hugging Face model): https://huggingface.co/hatmimoha/finance-article-titles-classifier", "refs"),
  N("López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley.", "refs"),
  N("United Nations, Sustainable Development Goals, Goal 8 and its targets: https://sdgs.un.org/goals/goal8", "refs"),
  N("United Nations, Goal 4 (Quality Education) and Goal 10 (Reduced Inequalities): https://sdgs.un.org/goals", "refs"),
);

// ---------- document ----------
const pageProps = { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } };
const doc = new Document({
  creator: "Range Predictor team",
  title: TITLE,
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 36, bold: true }, paragraph: { spacing: { before: 0, after: 300 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [
      { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "◦", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1440, hanging: 360 } } } }] },
    { reference: "objectives", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
    { reference: "refs", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "[%1]", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 540 } } } }] },
  ] },
  sections: [
    { properties: pageProps, children: [...cover, ...certificate, ...toc] },
    {
      properties: { ...pageProps, page: { ...pageProps.page, pageNumbers: { start: 1 } } },
      headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
        children: [new TextRun({ text: SHORT_TITLE, font: FONT, size: 18, color: "666666" })] })] }) },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
      children: body,
    },
  ],
});
const out = path.join(ROOT, "Range_Predictor_AAT_Report.docx");
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out); });
