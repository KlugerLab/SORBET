#!/usr/bin/perl
# Converts the supplementary tables saved in resources/gene_sets/curated/ (<paper>_raw.xlsx) to GMT files, one per paper
# (<paper>.gmt, next to the workbook), for the enrichment scripts (4_3_niche_markers.py, 5_4_scca_gene_set_enrichment.py;
# reader: SORBET/reasoning/enrichment.py read_gmt, which upper-cases the symbols).
#
# GMT line: NAME<TAB>description<TAB>gene<TAB>gene...  NAME = <PAPER>_<label as in the sheet>, upper case, runs of
# non-alphanumerics as "_" (checked unique across every curated file). The description records the paper, the sheet and
# the label as written. Gene lists are copied as they are: the sheet's order, exact repeats within a set dropped (reported),
# no symbol updates (e.g. Danaher's KIAA0125, today FAM30A: the enrichment scripts, and --panel here, map previous and
# alias symbols to the current HGNC symbol when matching sets to a panel; resources/gene_sets/hgnc_symbol_map.tsv, built by
# scripts/build_hgnc_symbol_map.pl). The one Excel artefact, an all-digit entry Excel made of a
# SEPT / MARCH / DEC symbol (a day number: Jerby-Arnon T CELL, 43344 = 1-Sep = SEPT1), is restored and reported. The
# workbooks are read with core Perl only (IO::Uncompress::Unzip, the sheet XML parsed directly).
#
# Tables (<stem>_raw.xlsx, <stem>_raw_<table>.xlsx or <stem>_raw.html -> sheet or HTML table; the GMT is <stem>.gmt; a workbook without a
# converter is skipped in the default run, refused when named):
#   bagaev_2021        "Gene Description" (Table S1): columns Gene, Gene signature; grouped by signature in the order of
#                      first appearance (29 signatures). The workbook's "SolidBlood Cancer (GMT)" sheet, the published
#                      29 Fges, differs: "Co-activation molecules" instead of the ligand / receptor split, "EMT signature"
#                      present, and other members in MHCI (no NLRC5), Checkpoint molecules (+ C10orf54, the old name
#                      of VSIR), Th2 signature (+ GATA3), Cancer-associated fibroblasts (no COL11A1, FN1); --bagaev_sheet gmt
#                      converts that sheet instead.
#   danaher_2017       "S4. Selected markers": columns Gene, Cell Type (14 cell types; "CD45" is the single gene PTPRC)
#   jerby-arnon_2018_s4 "TableS4A_resistance.program": the immune resistance program as two blocks (Induced: GENE (up) ...;
#                      Repressed: GENE (down) ...), each gene flagged 1 / 0 for its components. Sets: the whole block
#                      (Induced, Repressed: every gene listed) and one per flag column (Exclusion, Post-treatment,
#                      Functional immune resistance, up / down). Left out: the Exclusion seed and CDK7 targets columns
#                      (0-2 genes on the CosMx panel, never tested) and "Number of supporting evidences" (a count). The S3 workbook (cell-type signatures, Table S3B,
#                      converted earlier) is kept for reference but has no converter now; Tables S4B (alternative
#                      exclusion signatures) and S4C (macrophage signatures) are not converted.
#   sade-feldman_2018  "Gene markers-Fig2A-B" (the CD8 T-cell workbook): two blocks (title CD8_B or CD8_G above a header
#                      GeneName, P-value, mean expression in the two clusters); every listed gene is taken. CD8_B is the
#                      exhausted cluster (1114 genes), CD8_G the TCF7+ memory-like cluster (34). The enrichment scripts
#                      apply --min_size / --max_size to a set's panel genes (after intersecting with the panel), not to
#                      the lists here. The sheets of Fig2E and FigS2G (the same cells split by response) are
#                      not converted.
#   tirosh_2016_s3     "Sheet1" of Table S3: description rows, then a header row (T-cells, B-cells, Macrophages, Endothelial
#                      cells, CAFs, melanoma), genes below (quoted: the quotes are stripped); selected markers first, then
#                      every other cell-type-specific gene by significance, all taken (31-95 genes)
#   tirosh_2016_s7, _s8 "Sheet1" of Tables S7 / S8: description rows (the last starts "genes are sorted"), then 100 genes: the MITF
#                      program (most correlated with MITF) and the AXL program (most anti-correlated with the MITF
#                      program) of the malignant cells. The three workbooks make one tirosh_2016.gmt (8 sets).
#   tsoi_2018          "Table S3": columns Gene, Signature (7 differentiation subtypes and adjacent pairs: Undifferentiated,
#                      Neural crest-like, Transitory, Melanocytic, Undifferentiated-Neural crest-like, Neural crest-like-
#                      Transitory, Transitory-Melanocytic; the genes up-regulated in each)
#   hoek_2006          hoek_2006_raw.html, the author's page https://www.jurmo.ch/work_97.php (saved 2026-11-06): the 97
#                      Melanoma Phenotype-Specific Expression genes of Widmer et al. 2012, the update of Hoek et al. 2006's
#                      105 (no supplementary table exists); the first <table>, one row per probe (Symbol, ..., Phenotype
#                      Proliferative / Invasive); repeated probes of a gene and the probe without a symbol are left out
#
# Usage (from the repository root):
#   perl scripts/convert_curated_gene_sets.pl                    # every *_raw.xlsx in resources/gene_sets/curated
#   perl scripts/convert_curated_gene_sets.pl resources/gene_sets/curated/danaher_2017_raw.xlsx --dry_run
#   perl scripts/convert_curated_gene_sets.pl --panel resources/gene_sets/curated/cosmx_genes_ref.txt   # + panel intersection
#   options: --out_dir DIR (default: next to each workbook), --bagaev_sheet description|gmt, --dry_run (print, write nothing),
#            --panel FILE (a panel's genes, one per line: also writes panel_intersection_<panel>.tsv, every set's panel genes),
#            --hgnc FILE (symbol map used by --panel; default resources/gene_sets/hgnc_symbol_map.tsv; --hgnc "" matches
#            symbols as written)
use strict; use warnings;
use File::Basename qw(basename dirname);
use File::Spec;
use Getopt::Long;
use IO::Uncompress::Unzip qw($UnzipError);

my $CURATED = File::Spec->catdir(dirname(dirname(File::Spec->rel2abs($0))), "resources", "gene_sets", "curated");

# ------------------------------------------------------------------------------------------------ xlsx (core Perl)
sub member {  # the text of one file inside the zip
    my ($xlsx, $name) = @_;
    my $z = IO::Uncompress::Unzip->new($xlsx, Name => $name) or die "$xlsx: cannot read $name: $UnzipError\n";
    local $/; my $text = <$z>; $z->close; return $text;
}
sub has_member { my ($xlsx, $name) = @_; my $z = IO::Uncompress::Unzip->new($xlsx, Name => $name); return defined $z; }
sub unescape { my $t = shift; $t =~ s/&lt;/</g; $t =~ s/&gt;/>/g; $t =~ s/&quot;/"/g; $t =~ s/&apos;/'/g; $t =~ s/&#(\d+);/chr($1)/ge; $t =~ s/&amp;/&/g; return $t; }
sub col_index { my $n = 0; for my $ch (split //, shift) { last unless $ch =~ /[A-Za-z]/; $n = $n * 26 + ord(uc $ch) - 64 } return $n - 1; }

sub read_sheet {  # the sheet as a list of rows (lists of strings; a missing cell is ''), cell values as stored
    my ($xlsx, $sheet_name) = @_;
    my %rels = member($xlsx, 'xl/_rels/workbook.xml.rels') =~ /<Relationship\b[^>]*?\bId="([^"]+)"[^>]*?\bTarget="([^"]+)"/g;
    my (@names, $target); my $wb = member($xlsx, 'xl/workbook.xml');
    while ($wb =~ /<sheet\b([^>]*)\/?>/g) {
        my $attrs = $1; my ($name) = $attrs =~ /\bname="([^"]*)"/; my ($id) = $attrs =~ /\br:id="([^"]*)"/;
        push @names, unescape($name); $target = $rels{$id} if unescape($name) eq $sheet_name;
    }
    die "$xlsx: no sheet '$sheet_name'; sheets: @names\n" unless defined $target;
    $target =~ s{^/}{}; $target = "xl/$target" unless $target =~ m{^xl/};
    my @shared;
    if (has_member($xlsx, 'xl/sharedStrings.xml')) {
        my $ss = member($xlsx, 'xl/sharedStrings.xml');
        while ($ss =~ /<si>(.*?)<\/si>/gs) { my $si = $1; push @shared, unescape(join '', $si =~ /<t[^>]*>(.*?)<\/t>/gs); }
    }
    my (%rows, $max_row); $max_row = -1;
    my $xml = member($xlsx, $target);
    while ($xml =~ /<row\b([^>]*)>(.*?)<\/row>/gs) {
        my ($attrs, $body) = ($1, $2);
        my $i = ($attrs =~ /\br="(\d+)"/) ? $1 - 1 : $max_row + 1;
        my (%cells, $width); $width = 0;
        while ($body =~ /<c\b([^>]*?)(?:\/>|>(.*?)<\/c>)/gs) {
            my ($cattrs, $inner) = ($1, $2 // ''); my ($ref) = $cattrs =~ /\br="([A-Z]+\d+)"/; my ($t) = $cattrs =~ /\bt="([^"]*)"/;
            my $val = '';
            if (defined $t && $t eq 'inlineStr') { $val = unescape(join '', $inner =~ /<t[^>]*>(.*?)<\/t>/gs) }
            elsif ($inner =~ /<v>(.*?)<\/v>/s) { $val = (defined $t && $t eq 's') ? $shared[$1] : unescape($1) }
            my $j = col_index($ref); $cells{$j} = $val; $width = $j + 1 if $j + 1 > $width;
        }
        $rows{$i} = [map { $cells{$_} // '' } 0 .. $width - 1]; $max_row = $i if $i > $max_row;
    }
    return [map { $rows{$_} // [] } 0 .. $max_row];
}
sub read_html_table {  # the rows of the first <table> of an HTML file (cells as text, tags stripped), like read_sheet
    my $file = shift; local $/; open my $fh, '<', $file or die "$file: $!\n"; my $html = <$fh>; close $fh;
    my ($table) = $html =~ /<table\b[^>]*>(.*?)<\/table>/s; die "$file: no <table>\n" unless defined $table;
    my @rows;
    while ($table =~ /<tr\b[^>]*>(.*?)<\/tr>/sg) { push @rows, [map { (my $c = $_) =~ s/<[^>]+>//g; unescape($c) } $1 =~ /<td\b[^>]*>(.*?)<\/td>/sg] }
    return \@rows;
}
sub cell { my ($row, $j) = @_; my $v = $j < @$row ? $row->[$j] : ''; $v =~ s/^\s+|\s+$//g; return $v; }

# ------------------------------------------------------------------------------------------------ tables -> sets
sub find_header {  # index of the first row that starts with these labels
    my ($rows, @labels) = @_;
    for my $i (0 .. $#$rows) { my $ok = 1; for my $j (0 .. $#labels) { $ok = 0 if cell($rows->[$i], $j) ne $labels[$j] } return $i if $ok }
    die "no header row @labels\n";
}
sub long_table {  # two-column table (gene, group): [label, genes...] per group, in the order of first appearance
    my ($rows, $gene_label, $group_label) = @_;
    my $h = find_header($rows, $gene_label, $group_label); my (%set, @order);
    for my $row (@{$rows}[$h + 1 .. $#$rows]) {
        my ($g, $s) = (cell($row, 0), cell($row, 1));
        if ($g ne '' && $s ne '') { push @order, $s unless $set{$s}; push @{$set{$s}}, $g }
        elsif ($g ne '' || $s ne '') { print "    skipped row with a missing value: '$g' '$s'\n" }
    }
    return [map { [$_, @{$set{$_}}] } @order];
}
sub column_table {  # one set per column: the label in the header row (or, with header_label marking the columns, in the title row above)
    my ($rows, $header_row, $title_row, $header_label) = @_;
    my @labels; my $H = $rows->[$header_row];
    for my $j (0 .. $#$H) {
        my $lab = cell($H, $j);
        if (!defined $header_label) { push @labels, [$j, $lab] if $lab ne '' }
        elsif ($lab eq $header_label) { push @labels, [$j, cell($rows->[$title_row], $j)] }
    }
    return [map { my ($j, $lab) = @$_; [$lab, grep { $_ ne '' } map { cell($_, $j) } @{$rows}[$header_row + 1 .. $#$rows]] } @labels];
}
sub gmt_table {  # rows label, genes... (the first column, a group heading, ignored); rows without a label skipped
    my ($rows, $header_row) = @_; my @out;
    for my $row (@{$rows}[$header_row + 1 .. $#$rows]) {
        my $lab = cell($row, 1);
        if ($lab eq '') { print "    skipped row without a label: @{$row}[0 .. ($#$row < 3 ? $#$row : 3)]\n" if grep { cell($row, $_) ne '' } 0 .. $#$row; next }
        push @out, [$lab, grep { $_ ne '' } map { cell($row, $_) } 2 .. $#$row];
    }
    return \@out;
}

sub indicator_table {  # blocks: a GENE column (title in the row above) followed by 1 / 0 flag columns; sets: the whole block, then each flag
    my ($rows, $header_row, $gene_prefix) = @_; my @out; my $H = $rows->[$header_row];
    for my $j (0 .. $#$H) {
        next unless index(cell($H, $j), $gene_prefix) == 0;
        my @body = @{$rows}[$header_row + 1 .. $#$rows]; my @genes = map { cell($_, $j) } @body;
        push @out, [cell($rows->[$header_row - 1], $j), grep { $_ ne '' } @genes];
        for (my $k = $j + 1; $k <= $#$H && cell($H, $k) ne '' && index(cell($H, $k), $gene_prefix) != 0; $k++) {
            next if cell($H, $k) =~ /^Number of/;  # counts are not sets
            my @flags = map { cell($_, $k) } @body; my @members;
            for my $i (0 .. $#genes) { next if $genes[$i] eq ''; my $v = $flags[$i];
                if ($v eq '1') { push @members, $genes[$i] } elsif ($v ne '0') { print "    $genes[$i], " . cell($H, $k) . ": value '$v' is not 0 / 1, taken as 0\n" } }
            push @out, [cell($H, $k), @members];
        }
    }
    return \@out;
}

sub bagaev {
    my ($xlsx, $sheet) = @_;
    if ($sheet eq 'gmt') { my $rows = read_sheet($xlsx, "SolidBlood Cancer (GMT)");
        return (gmt_table($rows, find_header($rows, "ID", "Process/Signature")), "Bagaev et al. 2021 Cancer Cell, Table S1 sheet 'SolidBlood Cancer (GMT)'") }
    return (long_table(read_sheet($xlsx, "Gene Description"), "Gene", "Gene signature"), "Bagaev et al. 2021 Cancer Cell, Table S1 sheet 'Gene Description'");
}
sub danaher { return (long_table(read_sheet($_[0], "S4. Selected markers"), "Gene", "Cell Type"), "Danaher et al. 2017 JITC, sheet 'S4. Selected markers'") }
sub jerby_arnon_s4 { my $rows = read_sheet($_[0], "TableS4A_resistance.program");
    my $sets = [grep { $_->[0] !~ /seed|CDK7/i } @{indicator_table($rows, find_header($rows, "GENE (up)"), "GENE")}];  # seeds, CDK7: 0-2 CosMx panel genes
    return ($sets, "Jerby-Arnon et al. 2018 Cell, Table S4A (the immune resistance program)") }
sub sade_feldman { return (column_table(read_sheet($_[0], "Gene markers-Fig2A-B"), 1, 0, "GeneName"),
    "Sade-Feldman et al. 2018 Cell, sheet 'Gene markers-Fig2A-B' (CD8 T-cell clusters: CD8_B exhausted, CD8_G TCF7+ memory-like)") }

sub list_table {  # one column of genes from start_row down: [[label, genes...]]
    my ($rows, $start_row, $label) = @_;
    return [[$label, grep { $_ ne '' } map { cell($_, 0) } @{$rows}[$start_row .. $#$rows]]];
}
sub tsoi { return (long_table(read_sheet($_[0], "Table S3"), "Gene", "Signature"), "Tsoi et al. 2018 Cancer Cell, Table S3 (differentiation-subtype signatures: genes up-regulated in the subtype)") }
sub hoek { my $rows = read_html_table($_[0]);  # columns Probe set, Symbol, Title, Proliferative, Invasive, Phenotype; one row per probe
    my $n = grep { @$_ >= 6 && $_->[1] eq '---' } @$rows; print "    $n probe row(s) without a gene symbol left out\n" if $n;
    my (@r, %seen);  # one row per probe: keep a gene's first probe
    for my $row (grep { @$_ >= 6 && $_->[1] ne '---' } @$rows) { push @r, [$row->[1], $row->[5]] unless $seen{"$row->[5]\t$row->[1]"}++ }
    return (long_table(\@r, "Symbol", "Phenotype"), "Hoek et al. 2006 Pigment Cell Res, updated as the 97 MPSE genes of Widmer et al. 2012 PCMR (https://www.jurmo.ch/work_97.php, saved 2026-11-06)") }
sub tirosh_s3 { my $rows = read_sheet($_[0], "Sheet1"); return (column_table($rows, find_header($rows, "T-cells", "B-cells")), "Tirosh et al. 2016 Science, Table S3 (cell-type specific genes: selected markers first, then by significance)") }
sub tirosh_list { my $rows = read_sheet($_[0], "Sheet1"); my ($i) = grep { cell($rows->[$_], 0) =~ /^genes are sorted/ } 0 .. $#$rows;  # the last description row
    die "$_[0]: no 'genes are sorted' row\n" unless defined $i; return list_table($rows, $i + 1, $_[1]) }
sub tirosh_s7 { return (tirosh_list($_[0], "MITF program"), "Tirosh et al. 2016 Science, Table S7 (the 100 genes most correlated with MITF in malignant cells)") }
sub tirosh_s8 { return (tirosh_list($_[0], "AXL program"), "Tirosh et al. 2016 Science, Table S8 (the 100 genes most anti-correlated with the MITF program in malignant cells)") }

my %CONVERTERS = (  # workbook key (<stem>, or <stem>_<table> for <stem>_raw_<table>.xlsx) => [set-name prefix, converter]
    "bagaev_2021"       => ["BAGAEV",       \&bagaev],
    "danaher_2017"      => ["DANAHER",      \&danaher],
    "jerby-arnon_2018_s4" => ["JERBY_ARNON", \&jerby_arnon_s4],
    "sade-feldman_2018" => ["SADE_FELDMAN", \&sade_feldman],
    "tirosh_2016_s3"    => ["TIROSH",       \&tirosh_s3],
    "tirosh_2016_s7"    => ["TIROSH",       \&tirosh_s7],
    "tirosh_2016_s8"    => ["TIROSH",       \&tirosh_s8],
    "tsoi_2018"         => ["TSOI",         \&tsoi],
    "hoek_2006"         => ["HOEK",         \&hoek],
);
my %MONTH_GENES = (3 => "MARCH", 9 => "SEPT", 12 => "DEC");  # symbols Excel turns into dates (SEPT1 -> 1-Sep, stored as a day number)

sub excel_date_symbol {  # an all-digit entry read as an Excel day number: the symbol it was (SEPT<d>, MARCH<d>, DEC<d>), or undef
    my $text = shift; return undef unless $text =~ /^\d+$/;
    my @t = gmtime(($text - 25569) * 86400);  # Excel day 25569 = 1970-01-01
    my ($day, $month) = ($t[3], $t[4] + 1);
    return exists $MONTH_GENES{$month} ? "$MONTH_GENES{$month}$day" : undef;
}
sub set_name { my ($prefix, $label) = @_; (my $s = $label) =~ s/[^A-Za-z0-9]+/_/g; $s =~ s/^_+|_+$//g; return $prefix . "_" . uc $s; }
sub clean {  # strips, drops empty entries and exact repeats (order kept); reports repeats and unusual entries
    my ($label, @genes) = @_; my (@out, %seen);
    for my $g (@genes) {
        $g =~ s/^\s+|\s+$//g; $g =~ s/^['"]+|['"]+$//g; next if $g eq '';  # Tirosh S3 quotes its marker genes
        my $fix = excel_date_symbol($g); if (defined $fix) { print "    $label: $g is an Excel date (day number), restored to $fix\n"; $g = $fix }
        if ($seen{$g}++) { print "    $label: repeated $g, dropped\n"; next }
        print "    $label: unusual entry '$g' (kept)\n" unless $g =~ /^[A-Za-z0-9][A-Za-z0-9.\-_@\/]*$/;
        push @out, $g;
    }
    return @out;
}

sub workbook_key {  # (<stem>, converter key) of <stem>_raw.xlsx or <stem>_raw_<table>.xlsx; the key is undef without a converter
    my $base = basename(shift); return () unless $base =~ /^(.+?)_raw(?:_([A-Za-z0-9]+))?\.(?:xlsx|html)$/;
    my $key = defined $2 ? "$1_$2" : $1; return ($1, exists $CONVERTERS{$key} ? $key : undef);
}

sub convert {  # ($out_path, [[name, description, genes...], ...])
    my ($xlsx, $out_dir, $bagaev_sheet) = @_;
    my ($stem, $key) = workbook_key($xlsx);
    die "$xlsx: no converter (known: " . join(', ', sort keys %CONVERTERS) . ")\n" unless defined $key;
    my ($prefix, $conv) = @{$CONVERTERS{$key}};
    my ($sets, $source) = $key eq "bagaev_2021" ? $conv->($xlsx, $bagaev_sheet) : $conv->($xlsx);
    my (@lines, %names);
    for my $set (@$sets) {
        my ($label, @genes) = @$set; my $name = set_name($prefix, $label);
        die "$stem: labels '$names{$name}' and '$label' give the same name $name\n" if exists $names{$name};
        $names{$name} = $label;
        @genes = clean($label, @genes);
        if (!@genes) { print "    $label: no genes, skipped\n"; next }
        push @lines, [$name, "$source: $label", @genes];
    }
    my $out = File::Spec->catfile($out_dir // dirname(File::Spec->rel2abs($xlsx)), "$stem.gmt");
    return ($out, \@lines);
}

# ------------------------------------------------------------------------------------------------ main
my ($out_dir, $bagaev_sheet, $dry_run, $panel) = (undef, 'description', 0, undef);
my $hgnc = File::Spec->catfile(dirname($CURATED), 'hgnc_symbol_map.tsv');
GetOptions('out_dir=s' => \$out_dir, 'bagaev_sheet=s' => \$bagaev_sheet, 'dry_run' => \$dry_run, 'panel=s' => \$panel, 'hgnc=s' => \$hgnc)
    or die "options: --out_dir DIR --bagaev_sheet description|gmt --dry_run --panel FILE --hgnc FILE\n";
die "--bagaev_sheet: description or gmt\n" unless $bagaev_sheet =~ /^(description|gmt)$/;
my @files = @ARGV;
if (!@files) {  # the default run: every workbook with a converter (lock files ~$... and workbooks without one skipped)
    for my $f (sort(glob("$CURATED/*_raw*.xlsx"), glob("$CURATED/*_raw*.html"))) {
        next if basename($f) =~ /^~\$/;
        my ($stem, $key) = workbook_key($f);
        if (defined $key) { push @files, $f } else { print "$f: no converter, skipped\n" }
    }
}
die "no workbooks\n" unless @files;
my (@results, %by_out);  # [out, lines] per GMT, in order; several workbooks of one stem (<stem>_raw_<table>.xlsx) share a GMT
for my $f (@files) {
    print "$f\n";
    my ($out, $lines) = convert($f, $out_dir, $bagaev_sheet);
    my @sizes = map { @$_ - 2 } @$lines; @sizes = (0) unless @sizes;
    my ($min, $max) = (sort { $a <=> $b } @sizes)[0, -1];
    printf "  -> %s: %d sets, %d-%d genes\n", $out, scalar @$lines, $min, $max;
    for my $l (@$lines) { my ($name, $desc, @g) = @$l; printf "    %-48s %5d  %s%s\n", $name, scalar @g, join(' ', @g[0 .. ($#g < 5 ? $#g : 5)]), @g > 6 ? ' ...' : '' }
    if (!$by_out{$out}) { $by_out{$out} = [$out, []]; push @results, $by_out{$out} }
    for my $l (@$lines) { die "$out: set $l->[0] from more than one workbook\n" if grep { $_->[0] eq $l->[0] } @{$by_out{$out}[1]} }
    push @{$by_out{$out}[1]}, @$lines;
}
# names unique across the curated collection (read_gmt keys every file's sets by name)
my %seen; my %written = map { $_->[0] => 1 } @results;
for my $r (@results) { push @{$seen{$_->[0]}}, $r->[0] for @{$r->[1]} }
for my $other (glob(File::Spec->catfile($out_dir // dirname($results[0][0]), "*.gmt"))) {
    next if $written{$other};
    open my $fh, '<', $other or die "$other: $!\n";
    while (<$fh>) { my ($name) = split /\t/, $_, 2; $name =~ s/^\s+|\s+$//g if defined $name; push @{$seen{$name}}, $other if defined $name && $name ne '' }
    close $fh;
}
my @clashes = grep { @{$seen{$_}} > 1 } sort keys %seen;
die "set names in more than one file: " . join('; ', map { "$_: @{$seen{$_}}" } @clashes) . "\n" if @clashes;
exit 0 if $dry_run;
for my $r (@results) {
    my ($out, $lines) = @$r; mkdir dirname($out) unless -d dirname($out);
    open my $fh, '>', $out or die "$out: $!\n"; print $fh join("\t", @$_), "\n" for @$lines; close $fh;
    print "wrote $out\n";
}

# --panel FILE (one gene symbol per line, e.g. curated/cosmx_genes_ref.txt): the panel genes of every set of every .gmt in
# the output folder, matched as the enrichment scripts do (upper case, and set and panel symbols mapped to the current HGNC
# symbol with --hgnc: SORBET/reasoning/enrichment.py harmonize), to panel_intersection_<panel>.tsv there:
# set, file, panel_genes, published_genes (unique symbols after the map), tested (4 <= panel genes <= 300, the scripts'
# defaults), genes_in_panel (the panel's own names)
if (defined $panel) {
    my %hgnc;
    if (defined $hgnc && $hgnc ne '') {
        open my $hh, '<', $hgnc or die "$hgnc: $!\n";
        while (<$hh>) { next if /^#|^symbol\t/; chomp; my @f = split /\t/; $hgnc{uc $f[0]} = uc $f[1] if @f > 1 && $f[0] ne '' && $f[1] ne '' }
        close $hh;
    }
    my $canon = sub { my $u = uc shift; exists $hgnc{$u} ? $hgnc{$u} : $u };
    open my $ph, '<', $panel or die "$panel: $!\n"; my (%panel, @moved);
    while (<$ph>) { s/^\s+|\s+$//g; next if $_ eq ''; my $c = $canon->($_); push @moved, "$_ -> $c" if $c ne uc $_; $panel{$c} = $_ }
    close $ph;
    print "panel symbols read as their HGNC symbol (" . scalar(@moved) . "): @moved\n" if @moved;
    my $dir = $out_dir // dirname($results[0][0]);
    (my $pname = basename($panel)) =~ s/(_genes)?(_ref)?\.[^.]*$//;
    my $out = File::Spec->catfile($dir, "panel_intersection_$pname.tsv");
    open my $oh, '>', $out or die "$out: $!\n";
    print $oh join("\t", "set", "file", "panel_genes", "published_genes", "tested", "genes_in_panel"), "\n";
    my ($n_sets, $n_tested) = (0, 0);
    for my $gmt (sort glob(File::Spec->catfile($dir, "*.gmt"))) {
        open my $fh, '<', $gmt or die "$gmt: $!\n";
        while (<$fh>) {
            chomp; my ($name, $desc, @genes) = split /\t/; next unless defined $name && @genes;
            my %u = map { $canon->($_) => 1 } grep { $_ ne '' } @genes; my @hit = map { $panel{$_} } grep { $panel{$_} } sort keys %u;
            my $tested = (@hit >= 4 && @hit <= 300) ? "yes" : "no"; $n_sets++; $n_tested++ if $tested eq "yes";
            print $oh join("\t", $name, basename($gmt), scalar @hit, scalar keys %u, $tested, join(' ', @hit)), "\n";
        }
        close $fh;
    }
    close $oh; print "panel $panel: " . scalar(keys %panel) . " genes (symbol map: " . (keys %hgnc ? "$hgnc, " . scalar(keys %hgnc) . " symbols" : "none")
        . "); $n_tested of $n_sets sets with 4-300 panel genes -> $out\n";
}
