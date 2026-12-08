[xs ys zs]=sphere(50);

figure(20)
surf(xs,ys,zs,'EdgeColor','none')'

axis equal
colormap gray
hold on
plot3(y(:,1),y(:,2),y(:,3),'sb','MarkerFaceColor','blue')
plot3(x(:,1),x(:,2),x(:,3),'or','MarkerFaceColor','red')
hold off
%%
[xs ys zs]=sphere(50);

figure(20)
surf(xs,ys,zs,'EdgeColor','none')
axis equal
colormap gray
hold on
plot3(y1(:,1),y1(:,2),y1(:,3),'sb','MarkerFaceColor','blue')
plot3(x(:,1),x(:,2),x(:,3),'or','MarkerFaceColor','red')
hold off

%%

figure(20)
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         
axis equal
colormap gray
hold on
plot3(Rv(:,1),Rv(:,2),Rv(:,3),'sb','MarkerFaceColor','blue')
plot3(Xv(:,1),Xv(:,2),Xv(:,3),'or','MarkerFaceColor','red')
hold off

%%

figure(20)

axis equal
colormap gray
hold on
plot3(Wv(:,1),Wv(:,2),Wv(:,3),'sb','MarkerFaceColor','blue')
plot3(Xv(:,1),Xv(:,2),Xv(:,3),'or','MarkerFaceColor','red')
hold off

%%
    [xs ys zs]=sphere(50);
    
    figure(20)
    surf(xs,ys,zs,'EdgeColor','none')
    axis equal
    colormap gray
    hold on
    plot3(y{1}(:,1),y{1}(:,2),y{1}(:,3),'sb','MarkerFaceColor','blue')
    plot3(x(:,1),x(:,2),x(:,3),'or','MarkerFaceColor','red')
    hold off
