#!/usr/bin/env perl
# Build resources/gene_sets/hgnc_symbol_map.tsv: previous and alias gene symbols -> the current HGNC approved symbol,
# from the HGNC complete set (https://www.genenames.org/download/archive/; file hgnc_complete_set.txt).
#
#   perl scripts/build_hgnc_symbol_map.pl [--hgnc hgnc_complete_set.txt] [--out resources/gene_sets/hgnc_symbol_map.tsv]
#
# Without --hgnc, the current file is downloaded with curl from
#   https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt
# Output (TSV, header line, then one line per mapped symbol): symbol, hgnc_symbol, kind (previous | alias), hgnc_id.
# Rules (SORBET/reasoning/enrichment.py applies the map to gene sets and panels alike, so they are deliberately strict):
#   - approved symbols (status Approved) map to themselves and are not listed: an alias that is also an approved symbol
#     of another gene (e.g. old symbols reused) is never remapped;
#   - a previous symbol or alias is listed only when it points to exactly one approved gene (ambiguous ones dropped);
#   - matching is case-insensitive (symbols upper-cased, as the enrichment scripts do); withdrawn entries are skipped.
use strict; use warnings;
use Getopt::Long;
use File::Basename qw(dirname);
use File::Spec;

my ($hgnc, $out) = (undef, undef);
GetOptions('hgnc=s' => \$hgnc, 'out=s' => \$out) or die "options: --hgnc FILE --out FILE\n";
my $root = File::Spec->catdir(dirname(__FILE__), File::Spec->updir);
$out //= File::Spec->catfile($root, 'resources', 'gene_sets', 'hgnc_symbol_map.tsv');
my $url = 'https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt';
my $downloaded = 0;
unless (defined $hgnc) {
    $hgnc = File::Spec->catfile(File::Spec->tmpdir, "hgnc_complete_set_$$.txt");
    system('curl', '-sSL', '-o', $hgnc, $url) == 0 or die "download of $url failed\n";
    $downloaded = 1;
}

open my $fh, '<', $hgnc or die "$hgnc: $!\n";
chomp(my $header = <$fh>); my @cols = split /\t/, $header;
my %ci = map { $cols[$_] => $_ } 0 .. $#cols;
for (qw(hgnc_id symbol status alias_symbol prev_symbol)) { die "$hgnc: no column $_\n" unless exists $ci{$_} }
my (%approved, %from); # upper symbol -> [symbol, id]; upper alias -> { approved symbol -> kind }
my ($n_rows, $n_approved) = (0, 0);
while (my $line = <$fh>) {
    chomp $line; my @f = split /\t/, $line, -1; $n_rows++;
    next unless ($f[$ci{status}] // '') eq 'Approved';
    my ($id, $sym) = ($f[$ci{hgnc_id}], $f[$ci{symbol}]); $n_approved++;
    $approved{uc $sym} = [$sym, $id];
    for my $kind (['prev_symbol', 'previous'], ['alias_symbol', 'alias']) {
        for my $a (split /\|/, ($f[$ci{$kind->[0]}] // '')) {
            $a =~ s/^\s+|\s+$//g; $a =~ s/^"|"$//g; next if $a eq '';
            $from{uc $a}{$sym} //= $kind->[1];
        }
    }
}
close $fh;
unlink $hgnc if $downloaded;

my ($n_prev, $n_alias, $n_ambiguous, $n_is_approved) = (0, 0, 0, 0);
my @lines;
for my $a (sort keys %from) {
    if ($approved{$a}) { $n_is_approved++; next }
    my @targets = sort keys %{$from{$a}};
    if (@targets > 1) { $n_ambiguous++; next }
    my $kind = $from{$a}{$targets[0]};
    $kind eq 'previous' ? $n_prev++ : $n_alias++;
    push @lines, join("\t", $a, $targets[0], $kind, $approved{uc $targets[0]}[1]);
}
my @t = gmtime; my $date = sprintf '%04d-%02d-%02d', $t[5] + 1900, $t[4] + 1, $t[3];
open my $oh, '>', $out or die "$out: $!\n";
print $oh "# HGNC complete set " . ($downloaded ? "downloaded $date from $url" : "from $hgnc ($date)") . "; built by scripts/build_hgnc_symbol_map.pl\n";
print $oh "# $n_approved approved genes of $n_rows; $n_prev previous and $n_alias alias symbols mapped; dropped: $n_ambiguous ambiguous, $n_is_approved that are approved symbols themselves\n";
print $oh join("\t", qw(symbol hgnc_symbol kind hgnc_id)), "\n";
print $oh "$_\n" for @lines;
close $oh;
print "$out: $n_prev previous + $n_alias alias symbols -> approved symbol ($n_approved approved genes; dropped $n_ambiguous ambiguous, $n_is_approved approved elsewhere)\n";
