# Step 2 of the SML report: Word lays out report.docx, fills the Index / List of Figures / List of Tables page numbers,
# saves the .docx and exports the .pdf.   powershell -File fill_report_pages.ps1 <work_dir> <out_docx> <out_pdf>
param([string]$Work, [string]$OutDocx, [string]$OutPdf)
$toc = Get-Content "$Work\toc.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$w = New-Object -ComObject Word.Application; $w.Visible = $false
$d = $w.Documents.Open("$Work\report.docx")
$d.Repaginate()

$page = @{}
foreach ($p in $d.Paragraphs) {
  if ($p.Range.Information(12)) { continue }            # skip text inside tables (the index itself)
  $t = $p.Range.Text.Trim()
  if ($t -and -not $page.ContainsKey($t)) { $page[$t] = $p.Range.Information(3) }
}
function Fill($tableNo, $items) {
  $tb = $d.Tables($tableNo); $r = 2
  foreach ($it in $items) {
    if ($page.ContainsKey($it)) { $tb.Cell($r, 3).Range.Text = [string]$page[$it] } else { Write-Output "NOT FOUND: $it" }
    $r++
  }
}
Fill 1 $toc.index
Fill 2 $toc.figs
Fill 3 $toc.tabs
$d.Repaginate()
"pages: " + $d.ComputeStatistics(2)
$d.SaveAs2($OutDocx, 16)
$d.ExportAsFixedFormat($OutPdf, 17)
$d.Close($false); $w.Quit()
