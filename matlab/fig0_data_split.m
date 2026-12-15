%% Data split — Food Image Benchmark, group 2 (carbohydrates)
% One horizontal bar per set, split by photo source.
% Output: outputs/figures/fig0_data_split.pdf (report) and .png (slides)
clear; close all;

% ---- data: number of meals per set and photo source
sets = ["Training: fit the heads", "Local held-out: choose methods", ...
        "Validation (Codabench)", "Test, group 2 (Codabench)"];
%          Nutrition5k  January  ScaleSnap
N = [      1818,        522,     0;
            453,        130,     0;
            757,        217,     0;
              0,          0,   135];
srcNames = ["Nutrition5k (cafeteria)", "January (home)", "ScaleSnap (home, on a scale)"];

% ---- colours: categorical slots 1-3 (validated set) + text inks
C = [0.145 0.490 0.878;    % #257de0 blue
     0.957 0.447 0.188;    % #f47230 orange
     0.000 0.722 0.580];   % #00b894 aqua
ink1 = [0.098 0.098 0.098];   % #191919 primary text
ink2 = [0.400 0.400 0.400];   % #666666 secondary text
labelInk = {[1 1 1], ink1, ink1};  % white on blue, dark on orange / aqua
withComma = @(x) regexprep(sprintf('%d', x), '(\d)(?=(\d{3})+$)', '$1,');

% ---- bars
fig = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 18 9.5]);
ax = axes(fig); hold(ax, 'on');
y = [4.6 3.6 1.9 0.9];                       % two groups: labelled / labels hidden
for gx = 500:500:2500                                % recessive grid, drawn first so it sits behind the bars
    plot(ax, [gx gx], [0.4 5.45], '-', 'Color', [0.9 0.9 0.9], 'LineWidth', 0.75);
end
b = barh(ax, y, N, 0.6, 'stacked', 'EdgeColor', 'w', 'LineWidth', 2);
for k = 1:3
    b(k).FaceColor = C(k, :);
end

% ---- counts inside the segments, total at the end of each bar
left = [zeros(size(N, 1), 1), cumsum(N(:, 1:end-1), 2)];
for i = 1:size(N, 1)
    for k = 1:3
        if N(i, k) >= 200                      % label inside only when it fits
            text(ax, left(i, k) + N(i, k) / 2, y(i), withComma(N(i, k)), ...
                'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
                'FontSize', 9, 'FontWeight', 'bold', 'Color', labelInk{k});
        end
    end
    total = withComma(sum(N(i, :))) + " meals";
    small = N(i, :) > 0 & N(i, :) < 200 & nnz(N(i, :)) > 1;     % segment too small for its own label
    if any(small)
        total = total + " (" + withComma(N(i, find(small, 1))) + " " + ...
                extractBefore(srcNames(find(small, 1)), " (") + ")";
    end
    text(ax, sum(N(i, :)) + 45, y(i), total, ...
        'VerticalAlignment', 'middle', 'FontSize', 9, 'Color', ink1, 'BackgroundColor', 'w', 'Margin', 1);
end

% ---- group headers and separator
yline(ax, 2.75, '-', 'Color', [0.85 0.85 0.85], 'LineWidth', 1);
text(ax, 0, 5.2, "LABELS AVAILABLE  ·  2,923 training meals", ...
    'FontSize', 8.5, 'FontWeight', 'bold', 'Color', ink2, 'BackgroundColor', 'w', 'Margin', 1);
text(ax, 0, 2.5, "LABELS HIDDEN  ·  scored on Codabench", ...
    'FontSize', 8.5, 'FontWeight', 'bold', 'Color', ink2, 'BackgroundColor', 'w', 'Margin', 1);

% ---- axes styling: recessive grid, no y axis line
set(ax, 'YTick', [], 'YColor', 'none', 'TickLength', [0 0], ...       % no y axis line: set names drawn as text
    'FontSize', 9, 'XColor', ink2, 'Box', 'off', 'XGrid', 'off', 'XTick', 0:500:2500, 'Clipping', 'off');
b(1).BaseLine.Visible = 'off';          % no bar baseline at x = 0
for i = 1:numel(y)
    text(ax, -40, y(i), sets(i), 'HorizontalAlignment', 'right', 'VerticalAlignment', 'middle', ...
        'FontSize', 9, 'Color', ink1);
end
xlim(ax, [0 2900]); ylim(ax, [0.4 5.45]);
xlabel(ax, 'Number of meals', 'Color', ink2);
ax.XAxis.TickLabelFormat = '%,g';

legend(b, srcNames, 'Location', 'southoutside', 'Orientation', 'horizontal', ...
    'Box', 'off', 'FontSize', 9, 'TextColor', ink1);

ax.Position = [0.31 0.24 0.66 0.73];   % left margin for the set names
lg = findobj(fig, 'Type', 'Legend'); lg.Location = 'none';
lg.Position(1:2) = [0.5 - lg.Position(3) / 2, 0.01];

% ---- export
outDir = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'outputs', 'figures');
if ~exist(outDir, 'dir'), mkdir(outDir); end
exportgraphics(fig, fullfile(outDir, 'fig0_data_split.pdf'), 'ContentType', 'vector');
exportgraphics(fig, fullfile(outDir, 'fig0_data_split.png'), 'Resolution', 300);
