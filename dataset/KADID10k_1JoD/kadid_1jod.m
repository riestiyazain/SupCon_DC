%setup
% clear; clc;
addpath(genpath('code_imdistort'));


jnd ={};
parameter ={};
granularity = 10;
median_jod = 8.75;
tolerance_jod = 0.25;
step = 1;
for d=1:25
    distortion_category = d;
    % level=6;
    if distortion_category < 10
        distortion_name = "0"+ string(distortion_category);
    else
        distortion_name = string(distortion_category);
    end
    
    parfor i=1:81
        if i<10
            ref = ("I0"+string(i));
        else
            ref = ("I"+string(i));
        end
    
        im_ref = double(imread("../images/"+ref+".png"))/255;
        ppd = hdrvdp_pix_per_deg( 24, [1920 1200], 0.5 );
        % p_det{i} = res.P_det;
        
        res_JOD_dist = [];
        res_JOD = [];
        for j=1:5
            [im_dist,levels] = imdist_generator(im_ref, distortion_category, j);
            res = hdrvdp3('side-by-side',im_dist,im_ref,'sRGB-display',ppd, {'use_gpu', false, 'quiet', true}); 
            res_JOD_dist(j)=res.Q_JOD - median_jod;
            res_JOD(j) = res.Q_JOD;
        end
        [min_dist, idx] = min(abs(res_JOD_dist));
        if abs(min_dist) < tolerance_jod
            disp(min_dist)
            disp("appropriate level "+levels(idx)+" JoD "+res_JOD(idx))
            jnd{d,i}= res_JOD(idx);
            parameter{d,i} = levels(idx);
            [im_dist] = imdist_generator_adjust(im_ref, distortion_category, levels(idx));
            imwrite(im_dist,"level_half_final/"+ref+"_"+string(distortion_name)+"_half.png");
        else
            disp("need brute force")
            increment = 1;
            while abs(min_dist) > tolerance_jod
                if issorted(levels, 'strictascend') % for ascending distortio level
                    % disp("ascending")
                    if res_JOD_dist(idx) > 0
                        
                        % if the distance is positive, need to make the distortion
                        % stronger
                        disp("current level "+idx+" is too subtle, with distance of "+ res_JOD_dist(idx))
                        if idx<5 %kadid has 5 level default, for grid search init
                            new_level = levels(idx)+increment*(levels(idx+1) - levels(idx))/granularity;
                        else
                            new_level = levels(idx)+increment*(levels(idx) - levels(idx-1))/granularity;
                        end
                    else
                        % if the distance is negative, need to reduce the distortion
                        % strength 
                        disp("current level "+idx+" is too strong, with distance of "+ res_JOD_dist(idx))
                        if idx<5
                            new_level = levels(idx)-increment*(levels(idx+1) - levels(idx))/granularity;
                        else
                            new_level = levels(idx)-increment*(levels(idx) - levels(idx-1))/granularity;
                        end
                    
                    end
                else %for descending level
                    % disp("desending")
                    if res_JOD_dist(idx) > 0
                        
                        % if the distance is positive, need to make the distortion
                        % stronger (lower number)
                        disp("current level "+idx+" is too subtle, with distance of "+ res_JOD_dist(idx))
                        if idx<5 %kadid has 5 level default, for grid search init
                            new_level = levels(idx)-increment*(levels(idx) - levels(idx+1))/granularity;
                        else
                            new_level = levels(idx)-increment*(levels(idx-1) - levels(idx))/granularity;
                        end
                        disp("new level "+new_level)
                    else
                        % if the distance is negative, need to reduce the distortion
                        % strength  (higher number)
                        disp("current level "+idx+" is too strong, with distance of "+ res_JOD_dist(idx))
                        if idx<5
                            new_level = levels(idx)+increment*(levels(idx) - levels(idx+1))/granularity;
                        else
                            new_level = levels(idx)+increment*(levels(idx-1) - levels(idx))/granularity;
                        end
                        disp("new level "+new_level)
                    end
                end
                [im_dist] = imdist_generator_adjust(im_ref, distortion_category, new_level);
                res = hdrvdp3('side-by-side',im_dist,im_ref,'sRGB-display',ppd, {'use_gpu', false, 'quiet', true});
                min_dist = res.Q_JOD -  median_jod;
                jnd{d,i}= res.Q_JOD;
                parameter{d,i} = new_level;
                increment = increment+step;
                    if increment == granularity*step
                        disp("did not converge, break.")
                        break
                    end
            end
            disp("brute force done with JoD found "+string(res.Q_JOD))
            imwrite(im_dist,"level_half_final/"+ref+"_"+string(distortion_name)+"_half.png");
        end
    end
end