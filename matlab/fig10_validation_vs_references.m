%% Validation (974 photos): our 4 methods vs the 3 leaderboard references
clear; close all;

methods = ["No-skill baseline", "Zero-shot Gemini 3 Flash", "NutriLens (Gemini 3 Flash)", ...
           "1 · Gemini 3.5 Flash-Lite alone", "2 · Gemini 3.8 Flash alone", ...
           "3 · Gemini 3.8 Flash + ridge head", "4 · Routing (heads + Flash-Lite)"];
isRef = [true true true false false false false];

groupF1 = [0.27 0.65 0.70 0.74 0.76 0.76 0.84];
ingrF1  = [0.19 0.52 0.52 0.61 0.62 0.62 0.78];
weight  = [49.8 34.2 29.5 32.6 28.5 21.5 20.7];
carbs   = [13.7 9.0  7.9  9.7  7.8  6.4  6.5];

metrics = {groupF1, ingrF1, weight, carbs};
titles  = ["Food-group F1 (higher = better)", "Ingredient F1 (higher = better)", ...
           "Weight wMAPE, % (lower = better)", "Carbs MAE, g (lower = better)"];
formats = ["%.2f", "%.2f", "%.1f", "%.1f"];

% vertical positions: references on top, a gap, then our methods
y = [8 7 6 4 3 2 1];

figure('Units', 'centimeters', 'Position', [2 2 26 9]);
t = tiledlayout(1, 4, 'TileSpacing', 'compact', 'Padding', 'compact');

for m = 1:4
    ax = nexttile; hold(ax, 'on');
    v = metrics{m};
    bRef = barh(ax, y(isRef),  v(isRef),  0.6);      % references
    bUs  = barh(ax, y(~isRef), v(~isRef), 0.6);      % our methods
    for i = 1:numel(v)
        text(ax, v(i) + max(v) * 0.02, y(i), sprintf(formats(m), v(i)), ...
            'VerticalAlignment', 'middle', 'FontSize', 7);
    end
    xlim(ax, [0 max(v) * 1.3]); ylim(ax, [0.4 8.6]);
    title(ax, titles(m), 'FontSize', 9);
    [ys, order] = sort(y);
    if m == 1
        set(ax, 'YTick', ys, 'YTickLabel', methods(order));
        lg = legend(ax, [bRef bUs], ["Leaderboard references", "Our methods"], ...
            'Orientation', 'horizontal');
        lg.Layout.Tile = 'south';
    else
        set(ax, 'YTick', ys, 'YTickLabel', []);
    end
end
title(t, 'Validation (974 photos): our methods vs the leaderboard references', 'FontWeight', 'bold');

% exportgraphics(gcf, 'fig10_validation_vs_references.pdf', 'ContentType', 'vector');
