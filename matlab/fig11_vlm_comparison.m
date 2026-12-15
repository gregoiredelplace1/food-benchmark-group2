%% VLM comparison on 100 local held-out meals: hand-written prompt (test2) vs GEPA prompt (it11)
clear; close all;

models = ["Gemini 3.8 Flash", "Gemini 3.5 Flash-Lite", "Gemini 4 Hydrogen", ...
          "Qwen3-VL-8B (local)", "Qwen3-VL-2B (local)"];

% columns: [hand-written test2, GEPA it11]   (NaN = not tested)
mealScore = [0.674 0.715; 0.670 0.703; 0.671 NaN; 0.588 0.583; 0.484 NaN];
ingrF1    = [0.550 0.626; 0.563 0.611; 0.559 NaN; 0.524 0.510; NaN   NaN];
weight    = [24.7  27.0 ; 29.9  29.4 ; 24.9  NaN; 37.3  35.9 ; NaN   NaN];
carbs     = [9.4   9.2  ; 10.6  10.7 ; 9.0   NaN; 19.4  20.0 ; NaN   NaN];

metrics = {mealScore, ingrF1, weight, carbs};
titles  = ["Meal score (higher = better)", "Ingredient F1 (higher = better)", ...
           "Weight wMAPE, % (lower = better)", "Carbs MAE, g (lower = better)"];
formats = ["%.3f", "%.3f", "%.1f", "%.1f"];

figure('Units', 'centimeters', 'Position', [2 2 26 9]);
t = tiledlayout(1, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
y = numel(models):-1:1;                              % first model on top

for m = 1:4
    ax = nexttile; hold(ax, 'on');
    M = metrics{m};
    b = barh(ax, y, M, 'grouped');
    % value labels at the end of each bar
    for k = 1:2
        pos = b(k).XEndPoints;                       % barh: vertical position of each bar
        val = b(k).YEndPoints;                       % barh: length of each bar
        for i = 1:numel(models)
            if ~isnan(val(i))
                text(ax, val(i) * 1.02, pos(i), sprintf(formats(m), val(i)), ...
                    'VerticalAlignment', 'middle', 'FontSize', 7);
            end
        end
    end
    xlim(ax, [0 max(M, [], 'all') * 1.3]);
    title(ax, titles(m), 'FontSize', 9);
    if m == 1
        set(ax, 'YTick', fliplr(y), 'YTickLabel', fliplr(models));
    else
        set(ax, 'YTick', fliplr(y), 'YTickLabel', []);
    end
    if m == 1
        lg = legend(ax, b, ["Hand-written prompt (test2)", "GEPA prompt (it11)"], ...
            'Orientation', 'horizontal');
        lg.Layout.Tile = 'south';
    end
end
title(t, 'Vision-language models on 100 local held-out meals', 'FontWeight', 'bold');

% exportgraphics(gcf, 'fig11_vlm_comparison.pdf', 'ContentType', 'vector');
