%% 绘制消融试验对比图-时间对比
figure(1);
clf; 
hold on; 

% colors = [
%     0.9,0.3,0.00;        % OMVTWC
%     252/255,211/255,0;   % OMVTWC1
%     0.5,0.3,0.9333;      % OMVTWC2
%     0.1,0.8450,0.8;      % OMVTWC3
%     0.18431,0.3098,0.3098];% OMVTWC4

colors = [
    0.9,0.3,0.00;        % OMVTWC
    0.5,0.3,0.9333];     % OMVTWC2
barWidth = 0.7;  

% % ===== x=1 对应yale组 =====
% x_yale = 1;
% y_yale = [1.15, 1.45 ];
% h_yale = bar(x_yale, y_yale, barWidth); 
% 
% % ✅正确：遍历每一根柱子，修改FaceColor
% for i = 1:length(y_yale)
%     h_yale(i).FaceColor = colors(i,:);
% end

% ===== x=2 对应prokaryotic组 =====
x_prokaryotic = 1;
y_prokyotic = [5.85, 630.34 ];%prokaryotic 
h_prokyotic = bar(x_prokaryotic, y_prokyotic, barWidth); 

% ✅正确：遍历每一根柱子，修改FaceColor
for i = 1:length(y_prokyotic)
    h_prokyotic(i).FaceColor = colors(i,:);
end

% ===== x=2 对应BDGP组 =====
x_bdgp = 2;
y_bdgp = [65.97,270.17];
% y_nmi = [0.9508,0.9268,0.1350]*100;%100leaves NMI
h_bdgp = bar(x_bdgp, y_bdgp, barWidth); 

for i = 1:length(y_bdgp)
    h_bdgp(i).FaceColor = colors(i,:);
end
% ======x=3 对应100leaves======
x_100leaves = 3;
y_100leaves = [35.94,113.82];
h_ari = bar(x_100leaves, y_100leaves, barWidth); 

for i = 1:length(y_100leaves)
    h_ari(i).FaceColor = colors(i,:);
end

%% ========== 给全部柱子添加顶部数值标签 ==========
offset = 0.1;

% ACC组全部柱子
xpos_acc = [h_prokyotic.XEndPoints];
for ii = 1:length(xpos_acc)
    text(xpos_acc(ii), y_prokyotic(ii)+offset, sprintf('%.2f',y_prokyotic(ii)),...
        'HorizontalAlignment','center',...
        'VerticalAlignment','bottom',...
        'FontSize',10,'FontName','Times New Roman');
end

% NMI组全部柱子
xpos_nmi = [h_bdgp.XEndPoints];
for ii = 1:length(xpos_nmi)
    text(xpos_nmi(ii), y_bdgp(ii)+offset, sprintf('%.2f',y_bdgp(ii)),...
        'HorizontalAlignment','center',...
        'VerticalAlignment','bottom',...
        'FontSize',10,'FontName','Times New Roman');
end
xpos_ari = [h_ari.XEndPoints];
for ii = 1:length(xpos_ari)
    text(xpos_ari(ii), y_100leaves(ii)+offset, sprintf('%.2f',y_100leaves(ii)),...
        'HorizontalAlignment','center',...
        'VerticalAlignment','bottom',...
        'FontSize',10,'FontName','Times New Roman');
end
%% 坐标轴、图例
xticks([1,2,3]);
xticklabels({'Prokyotic','BDGP','100Leaves'});   % 对应你的图！x轴是指标
ylim([0,700]);

legend('MVCGKB', 'MVCGKB2', ...
'Interpreter', 'latex', 'FontName', 'Times New Roman', 'FontSize', 10,'Location','best');

set(gca, 'FontName', 'Times New Roman', 'FontSize', 10); 
grid on; 
box on; 
hold off;
