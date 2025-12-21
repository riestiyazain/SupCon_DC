function [distort_I] = imdist_generator_adjust(im, dist_type, new_level)
% given the image, distortion type id and distortion level, generate
% distorted image

im = mapmm(im);
switch dist_type
    case 1
        distort_I = imblurgauss(im, new_level);
    case 2
        distort_I = imblurlens(im, new_level);
    case 3
        distort_I = imblurmotion(im, new_level);
    case 4
        distort_I = imcolordiffuse(im, new_level);
    case 5
        distort_I = imcolorshift(im, new_level);
    case 6
        distort_I = imcolorquantize(im, new_level);
    case 7
        distort_I = imcolorsaturate(im, new_level);
    case 8
        distort_I = imsaturate(im, new_level);
    case 9
        distort_I = imcompressjp2k(im, new_level);
    case 10
        distort_I = imcompressjpeg(im, new_level);
    case 11
        distort_I = imnoisegauss(im, new_level);
    case 12
        distort_I = imnoisecolorcomp(im, new_level);
    case 13
        distort_I = imnoiseimpulse(im, new_level);
    case 14
        distort_I = imnoisemultiplicative(im, new_level);
    case 15
        distort_I = imdenoise(im, new_level);
    case 16
        distort_I = imbrighten(im, new_level);
    case 17
        distort_I = imdarken(im, new_level);
    case 18
        distort_I = immeanshift(im, new_level);
    case 19
        distort_I = imjitter(im, new_level);
    case 20
        distort_I = imnoneccentricity(im, new_level);
    case 21
        distort_I = impixelate(im, new_level); 
    case 22
        new_level = round(new_level);
        distort_I = imnoisequantize(im, new_level); 
    case 23
        distort_I = imcolorblock(im, new_level); 
    case 24
        distort_I = imsharpenHi(im, new_level);
    case 25
        distort_I = imcontrastc(im, new_level);
    otherwise
        error('Unknown distortion type!')
end
distort_I = mapmm(distort_I);

end