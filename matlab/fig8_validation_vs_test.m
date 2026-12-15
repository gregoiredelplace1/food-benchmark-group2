%% Same method on validation (974 photos) and test (135 group-2 photos)
clear; close all;

methods = ["1 · Gemini 3.5 Flash-Lite alone", "2 · Gemini 3.8 Flash alone", ...
           "3 · Gemini 3.8 Flash + ridge head", "4 · Routing (heads + Flash-Lite)"];

% columns: [validation, test]
ingrF1  = [0.605 0.611; 0.622 0.629; 0.622 0.629; 0.779 0.611];
groupF1 = [0.742 0.721; 0.755 0.699; 0.755 0.699; 0.844 0.721];
weight  = [32.56 18.79; 28.48 14.91; 21.48 21.53; 20.71 32.87];
carbs   = [9.7   18.4 ; 7.8   17.8 ; 6.4   20.8 ; 6.5   20.2 ];

metrics = {ingrF1, groupF1, weight, carbs};
titles  = ["Ingredient F1 (higher = better)", "Food-group F1 (higher = better)", ...
           "Weight wMAPE, % (lower = better)", "Carbs MAE, g (lower = better)"];
formats = ["%.2f", "%.2f", "%.2f", "%.1f"];   % weight with 2 decimals: method 3 is 21.48 vs 21.53

figure('Units', 'centimeters', 'Position', [2 2 26 8]);
t = tiledlayout(1, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
y = numel(methods):-1:1;                             % method 1 on top

for m = 1:4
    ax = nexttile; hold(ax, 'on');
    M = metrics{m};
    b = barh(ax, y, M, 'grouped');                   % b(1) = validation, b(2) = test
    for k = 1:2
        pos = b(k).XEndPoints;                       % barh: vertical position of each bar
        val = b(k).YEndPoints;                       % barh: length of each bar
        for i = 1:numel(methods)
            text(ax, val(i) + max(M, [], 'all') * 0.02, pos(i), sprintf(formats(m), val(i)), ...
                'VerticalAlignment', 'middle', 'FontSize', 7);
        end
    end
    xlim(ax, [0 max(M, [], 'all') * 1.3]);
    title(ax, titles(m), 'FontSize', 9);
    if m == 1
        set(ax, 'YTick', fliplr(y), 'YTickLabel', fliplr(methods));
        lg = legend(ax, b, ["Validation (n = 974)", "Test, group 2 (n = 135)"], ...
            'Orientation', 'horizontal');
        lg.Layout.Tile = 'south';
    else
        set(ax, 'YTick', fliplr(y), 'YTickLabel', []);
    end
end
title(t, 'Same method on validation and test', 'FontWeight', 'bold');

% exportgraphics(gcf, 'fig8_validation_vs_test.pdf', 'ContentType', 'vector');
