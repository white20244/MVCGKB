%% 绘制消融试验对比图 - 修复全部柱子标签
figure(1);
clf; 
hold on; 

colors = [
    0.9,0.3,0.00;        % OMVTWC
    252/255,211/255,0;   % OMVTWC1
    0.5,0.3,0.9333;      % OMVTWC2
    0.1,0.8450,0.8;      % OMVTWC3
    0.18431,0.3098,0.3098];% OMVTWC4
% 
% colors = [
%     0.9,0.3,0.00;        % OMVTWC
%     252/255,211/255,0;   % OMVTWC1
%     0.5,0.3,0.9333];     % OMVTWC2
barWidth = 0.7;  

% ===== x=1 对应ACC组 =====
x_acc = 1;
% y_acc = [0.7967,0.7840,0.6280,0.7641,0.4864]*100;%Prokyotic ACC
y_acc = [0.9676,0.9540,0.9676,0.8236,0.8236]*100;%BDGP ACC
h_acc = bar(x_acc, y_acc, barWidth); 

% ✅正确：遍历每一根柱子，修改FaceColor
for i = 1:length(y_acc)
    h_acc(i).FaceColor = colors(i,:);
end

% ===== x=2 对应ARI组 =====
x_ari = 2;
% y_ari = [0.5492,0.5285,0.2765,0.4966,0.1368]*100;%yale ARI
y_nmi = [0.9220,0.8893,0.9220,0.6937,0.6937]*100;%BDGP ARI
h_ari = bar(x_ari, y_ari, barWidth); 

for i = 1:length(y_ari)
    h_ari(i).FaceColor = colors(i,:);
end

%% ========== 给全部柱子添加顶部数值标签 ==========
offset = 1.2;

% ACC组全部柱子
xpos_acc = [h_acc.XEndPoints];
for ii = 1:length(xpos_acc)
    text(xpos_acc(ii), y_acc(ii)+offset, sprintf('%.2f',y_acc(ii)),...
        'HorizontalAlignment','center',...
        'VerticalAlignment','bottom',...
        'FontSize',10,'FontName','Times New Roman');
end

% ARI组全部柱子
xpos_ari = [h_ari.XEndPoints];
for ii = 1:length(xpos_ari)
    text(xpos_ari(ii), y_ari(ii)+offset, sprintf('%.2f',y_ari(ii)),...
        'HorizontalAlignment','center',...
        'VerticalAlignment','bottom',...
        'FontSize',10,'FontName','Times New Roman');
end

%% 坐标轴、图例
xticks([1,2]);
xticklabels({'ACC','ARI'});   % 对应你的图！x轴是指标
ylim([0,105]);

legend('MVCGKB', 'MVCGKB1', 'MVCGKB2', 'MVCGKB3','MVCGKB4',...
'Interpreter', 'latex', 'FontName', 'Times New Roman', 'FontSize', 10,'Location','best');

set(gca, 'FontName', 'Times New Roman', 'FontSize', 10); 
grid on; 
box on; 
hold off;
