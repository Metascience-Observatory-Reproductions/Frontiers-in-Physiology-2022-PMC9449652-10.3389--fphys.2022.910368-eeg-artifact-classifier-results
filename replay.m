% Regenerate the mean values of Table 4 of Zangeneh Soroush et al., "EEG artifact removal using
% sub-space decomposition, nonlinear dynamics, stationary wavelet transform and machine learning
% algorithms", Front. Physiol. 13:910368 (2022), https://doi.org/10.3389/fphys.2022.910368
% from MATLAB's default random stream.  Runs in MATLAB and in GNU Octave.
%
%   rng('default'); z = randn(48, 4); acc = 95 + z;
%
% Column j of z is one dataset (SCEEG, SSCEEG1, SSCEEG2, RCEEG); its 48 rows are Table 4's rows from
% top to bottom.  A cell is reproduced when the printed mean equals round(95 + z, 2).
%
% MATLAB: rng('default'); randn is MATLAB's own.  Octave's randn is a different algorithm, so there
% the same Mersenne Twister state (mt19937_seed5489_state.txt: 624 words, then a position line) is
% loaded into zig_randn_from_state.m, which rebuilds MATLAB's ziggurat transform.

nrow = 48; nds = 4;
if exist('OCTAVE_VERSION', 'builtin')
  z = zig_randn_from_state(nrow * nds, 'mt19937_seed5489_state.txt');
else
  rng('default');
  z = randn(nrow * nds, 1);
end
z = reshape(z, nrow, nds);
printf('first draws: %.4f %.4f %.4f %.4f  (MATLAB: 0.5377 1.8339 -2.2588 0.8622)\n', z(1:4, 1));

% published means (text before the plus-minus sign), columns 4-7 of the CSV
fid = fopen('PMC9449652-table4.csv'); fgetl(fid);
pub = zeros(nrow, nds);
for i = 1:nrow
  p = strsplit(fgetl(fid), ',', 'CollapseDelimiters', false);
  for j = 1:nds
    tok = regexp(p{3 + j}, '^\s*([0-9.]+)', 'tokens', 'once');
    pub(i, j) = str2double(tok{1});
  end
end
fclose(fid);

names = {'SCEEG', 'SSCEEG1', 'SSCEEG2', 'RCEEG'};
expect_exact = [30 32 29 27]; expect_whole = [17 16 19 21]; expect_other = [1 0 0 0];
gen = 95 + z;
d = pub - gen;
half = 0.005 + 1e-9;
isexact = abs(d) <= half;
iswhole = ~isexact & abs(d - round(d)) <= half;
isother = ~isexact & ~iswhole;
for j = 1:nds
  printf('%s: %d of %d mean cells equal round(95 + z, 2); %d more have the same two decimals but differ by a whole number (not counted); %d not explained\n', ...
         names{j}, sum(isexact(:, j)), nrow, sum(iswhole(:, j)), sum(isother(:, j)));
end
if ~isequal(sum(isexact), expect_exact) || ~isequal(sum(iswhole), expect_whole) || ~isequal(sum(isother), expect_other)
  error('unexpected counts');
end
printf('\n%d of %d claimed values reproduced (Table 4 mean cells, MATLAB randn, rng(''default''), 95 + z).\n', ...
       sum(isexact(:)), sum(expect_exact));
